// Flat C API over Recast/Detour for room navigation (the WASM boundary of waifu-navigation).
//
// Contract (see README.md, "WASM boundary"):
// * Every function takes a navmesh handle from rn_create (an index into a fixed table, never a pointer), and
//   every value read from the caller is validated here before anything changes: non-finite numbers, values
//   out of range, counts over the limits below and malformed shape records return a negative error code.
//   Recast and Detour do not validate their input (a NaN vertex or an out-of-range triangle index reads out
//   of bounds), so no caller value reaches them unchecked.
// * The world is a fixed rectangle cut into square tiles (Detour's tiled navmesh). Walkable floor pieces
//   (triangles, by id) are rasterised per tile into a compact heightfield padded by a border, with each floor
//   cell's nearest floor edge; tiles are built for the floor they hold, so pieces can be added and removed
//   (regions streamed in and out). Obstacles are not rasterised: they are volumes (oriented boxes, vertical
//   cylinders, convex point hulls) whose exact planar distance to each floor cell is computed.
// * Agent radius: each query names a radius, rounded up to a class (a multiple of radiusStep). A class is a
//   tiled Detour mesh of the floor at least the class radius (plus a margin) from every floor edge and
//   obstacle, built from the shared tile heightfields on the class's first use. A change (floor piece or
//   obstacle) marks only the tiles it can affect; a class rebuilds those tiles at its next use. At most
//   RN_MAX_CLASSES classes are kept (least recently used goes).
// * A query may ignore one obstacle (walking up to a seat). Cells kept out only by one obstacle (their
//   clearance without it is enough) become polygons of their own with area RN_AREA_OWNED and the obstacle's
//   slot + 1 in their flags; the query filter admits them only when that obstacle is ignored.
// * Queries are synchronous; results are written into caller buffers.
#include "DetourCommon.h"
#include "DetourNavMesh.h"
#include "DetourNavMeshBuilder.h"
#include "DetourNavMeshQuery.h"
#include "Recast.h"
#include <emscripten/emscripten.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef DT_VIRTUAL_QUERYFILTER
#error "DT_VIRTUAL_QUERYFILTER must be defined (the shim's query filter overrides passFilter)"
#endif

// Exported functions: C linkage, kept by the linker.
#define RN_API extern "C" EMSCRIPTEN_KEEPALIVE

// Error codes (negative returns).
#define RN_ERR_LIMIT ( -1 )
#define RN_ERR_NONFINITE ( -2 )
#define RN_ERR_QUAT ( -3 )
#define RN_ERR_HANDLE ( -4 )
#define RN_ERR_PARAM ( -5 )
#define RN_ERR_STATE ( -6 )
#define RN_ERR_MEMORY ( -7 )
#define RN_ERR_BUILD ( -8 )
// spanAt's "no walkable span here", distinct from every RN_ERR_* code.
#define RN_NO_SPAN ( -1000 )

// Limits.
#define RN_MAX_NAVMESHES 32
#define RN_MAX_TILES 1024
#define RN_MAX_FLOORS 64
#define RN_MAX_CLASSES 4
#define RN_MAX_OBSTACLES 63
#define RN_MAX_SHAPES 32
#define RN_MAX_HULL_POINTS 64
#define RN_MAX_FLOOR_VERTS ( 1 << 18 )
#define RN_MAX_FLOOR_TRIS ( 1 << 18 )
#define RN_MAX_CELLS ( 1 << 22 )
#define RN_MAX_RADIUS 2.0f
#define RN_MAX_COORD 1.0e5f
#define RN_MAX_PATH_POLYS 2048
#define RN_MAX_STRAIGHT 1024
#define RN_MAX_BATCH 65536
#define RN_QUERY_NODES 8192

#define RN_CONFIG_FLOATS 19
#define RN_STATS_FLOATS 16
#define RN_PATH_HEADER 12

// Polygon areas: clear of everything, or kept out only by the obstacle in the polygon's flags.
#define RN_AREA_CLEAR 2
#define RN_AREA_OWNED 1

enum
{
	RN_SHAPE_BOX = 1,
	RN_SHAPE_CYLINDER = 2,
	RN_SHAPE_HULL = 3
};

enum
{
	RN_PARTITION_WATERSHED = 0,
	RN_PARTITION_MONOTONE = 1,
	RN_PARTITION_LAYERS = 2
};

// An obstacle shape: a convex footprint in XZ (counter-clockwise hull, or a circle) over a vertical range.
struct rnShape
{
	int kind; // RN_SHAPE_CYLINDER: circle; otherwise polygon
	int n;
	float xz[2 * RN_MAX_HULL_POINTS];
	float cx, cz, r;
	float ymin, ymax;
	float bmin[2], bmax[2];
};

struct rnObstacle
{
	int used;
	int nshapes;
	rnShape* shapes;
	float bmin[2], bmax[2];
};

struct rnConfig
{
	float cs, ch, agentHeight, agentClimb, maxSlope;
	float radiusStep, radiusMax, margin;
	float edgeMaxError, edgeMaxLen, detailSampleDist, detailSampleMaxError;
	int partition, minRegionArea, tileCells;
	float worldMin[2], worldMax[2];
};

// A walkable floor piece (triangles).
struct rnFloor
{
	int used;
	float* verts;
	int nverts;
	int* tris;
	int ntris;
	float bmin[3], bmax[3];
};

// A tile's shared floor data: the padded compact heightfield and per span: walkable flag, cell index, nearest
// floor-edge point (x, z; FLT_MAX: none). chf == NULL with built set: no floor span in the tile.
struct rnTile
{
	unsigned int version; // bumped by every change that can affect the tile
	int hasFloor;         // some floor piece overlaps the tile's own (unpadded) area
	int built;
	rcCompactHeightfield* chf;
	unsigned char* walk;
	int* spanCell;
	float* seed;
};

// A radius class: a tiled Detour mesh and the tile versions it was built from.
struct rnClass
{
	int used;
	int index; // radius = index * radiusStep
	unsigned int lastUse;
	unsigned int builtVersion; // the navmesh version when every tile was last brought up to date
	dtNavMesh* nav;
	dtNavMeshQuery* query;
	unsigned int* tileVersion; // per tile; 0: never built
};

struct rnNavmesh
{
	rnConfig cfg;
	int tilesX, tilesZ, border;
	float tileSize; // m
	rnFloor floors[RN_MAX_FLOORS];
	rnObstacle obstacles[RN_MAX_OBSTACLES];
	rnTile* tiles;
	rnClass classes[RN_MAX_CLASSES];
	unsigned int version;
	unsigned int clock;
	float stats[RN_STATS_FLOATS];
};

static rnNavmesh* g_meshes[RN_MAX_NAVMESHES];

// ------------------------------------------------------------------------------------------------
// Validation helpers
// ------------------------------------------------------------------------------------------------

static int allFinite( const float* v, int n )
{
	for ( int i = 0; i < n; ++i )
	{
		if ( !isfinite( v[i] ) )
			return 0;
	}
	return 1;
}

static int inCoordRange( const float* v, int n )
{
	for ( int i = 0; i < n; ++i )
	{
		if ( fabsf( v[i] ) > RN_MAX_COORD )
			return 0;
	}
	return 1;
}

static rnNavmesh* meshOf( int handle )
{
	if ( handle < 1 || handle > RN_MAX_NAVMESHES )
		return NULL;
	return g_meshes[handle - 1];
}

// An integer carried in a float record (shape kinds, point counts): exact and in [lo, hi], else -1.
static int recordInt( float v, int lo, int hi )
{
	if ( !isfinite( v ) || v != floorf( v ) || v < (float)lo || v > (float)hi )
		return -1;
	return (int)v;
}

// ------------------------------------------------------------------------------------------------
// Geometry
// ------------------------------------------------------------------------------------------------

static float cross2( float ox, float oz, float ax, float az, float bx, float bz )
{
	return ( ax - ox ) * ( bz - oz ) - ( az - oz ) * ( bx - ox );
}

static int cmpPoint( const void* a, const void* b )
{
	const float* p = (const float*)a;
	const float* q = (const float*)b;
	if ( p[0] < q[0] )
		return -1;
	if ( p[0] > q[0] )
		return 1;
	if ( p[1] < q[1] )
		return -1;
	if ( p[1] > q[1] )
		return 1;
	return 0;
}

// Convex hull of n points (x, z pairs; sorted in place) into out (counter-clockwise seen from +Y, i.e. with
// x right and z down the page; any consistent winding works for the inside test below). Returns the vertex
// count (< 3 when degenerate). Andrew's monotone chain: deterministic for a given input.
static int convexHull( float* pts, int n, float* out )
{
	qsort( pts, n, 2 * sizeof( float ), cmpPoint );
	int k = 0;
	for ( int i = 0; i < n; ++i )
	{
		while ( k >= 2 && cross2( out[2 * ( k - 2 )], out[2 * ( k - 2 ) + 1], out[2 * ( k - 1 )], out[2 * ( k - 1 ) + 1], pts[2 * i], pts[2 * i + 1] ) <= 0.0f )
			--k;
		out[2 * k] = pts[2 * i];
		out[2 * k + 1] = pts[2 * i + 1];
		++k;
	}
	for ( int i = n - 2, lower = k + 1; i >= 0; --i )
	{
		while ( k >= lower && cross2( out[2 * ( k - 2 )], out[2 * ( k - 2 ) + 1], out[2 * ( k - 1 )], out[2 * ( k - 1 ) + 1], pts[2 * i], pts[2 * i + 1] ) <= 0.0f )
			--k;
		out[2 * k] = pts[2 * i];
		out[2 * k + 1] = pts[2 * i + 1];
		++k;
	}
	return k - 1;
}

static float segDist( float px, float pz, float ax, float az, float bx, float bz )
{
	float dx = bx - ax, dz = bz - az;
	float len2 = dx * dx + dz * dz;
	float t = len2 > 0.0f ? ( ( px - ax ) * dx + ( pz - az ) * dz ) / len2 : 0.0f;
	t = t < 0.0f ? 0.0f : ( t > 1.0f ? 1.0f : t );
	float ex = ax + t * dx - px, ez = az + t * dz - pz;
	return sqrtf( ex * ex + ez * ez );
}

// Planar distance from (px, pz) to the shape's footprint (0 inside).
static float shapeDist( const rnShape* s, float px, float pz )
{
	if ( s->kind == RN_SHAPE_CYLINDER )
	{
		float dx = px - s->cx, dz = pz - s->cz;
		float d = sqrtf( dx * dx + dz * dz ) - s->r;
		return d > 0.0f ? d : 0.0f;
	}
	int inside = 1;
	float best = FLT_MAX;
	for ( int i = 0, j = s->n - 1; i < s->n; j = i++ )
	{
		const float* a = &s->xz[2 * j];
		const float* b = &s->xz[2 * i];
		if ( cross2( a[0], a[1], b[0], b[1], px, pz ) < 0.0f )
			inside = 0;
		float d = segDist( px, pz, a[0], a[1], b[0], b[1] );
		if ( d < best )
			best = d;
	}
	return inside ? 0.0f : best;
}

// Whether a shape occupies the space an agent standing on a floor at height y needs: it starts below the
// agent's head and ends above the floor (one cell height of tolerance for the floor's quantisation).
static int shapeBlocksFloor( const rnShape* s, float y, const rnConfig* c )
{
	return s->ymin < y + c->agentHeight && s->ymax > y - c->ch;
}

// Planar distance between two convex polygons (0 when they overlap): separating-axis overlap test, else the
// smallest vertex-edge distance.
static float polyPolyDist( const float* a, int na, const float* b, int nb )
{
	for ( int pass = 0; pass < 2; ++pass )
	{
		const float* p = pass ? b : a;
		int np = pass ? nb : na;
		const float* q = pass ? a : b;
		int nq = pass ? na : nb;
		for ( int i = 0, j = np - 1; i < np; j = i++ )
		{
			float ex = p[2 * i] - p[2 * j], ez = p[2 * i + 1] - p[2 * j + 1];
			float nx = ez, nz = -ex; // outward normal for the hull's winding (inside: cross >= 0)
			float pmax = -FLT_MAX, qmin = FLT_MAX;
			for ( int k = 0; k < np; ++k )
			{
				float d = p[2 * k] * nx + p[2 * k + 1] * nz;
				if ( d > pmax )
					pmax = d;
			}
			for ( int k = 0; k < nq; ++k )
			{
				float d = q[2 * k] * nx + q[2 * k + 1] * nz;
				if ( d < qmin )
					qmin = d;
			}
			if ( qmin > pmax )
				goto separated;
		}
	}
	return 0.0f;
separated:
	float best = FLT_MAX;
	for ( int pass = 0; pass < 2; ++pass )
	{
		const float* p = pass ? b : a;
		int np = pass ? nb : na;
		const float* q = pass ? a : b;
		int nq = pass ? na : nb;
		for ( int k = 0; k < np; ++k )
		{
			for ( int i = 0, j = nq - 1; i < nq; j = i++ )
			{
				float d = segDist( p[2 * k], p[2 * k + 1], q[2 * j], q[2 * j + 1], q[2 * i], q[2 * i + 1] );
				if ( d < best )
					best = d;
			}
		}
	}
	return best;
}

// Planar distance from a convex polygon to a shape's footprint.
static float polyShapeDist( const float* poly, int n, const rnShape* s )
{
	if ( s->kind == RN_SHAPE_CYLINDER )
	{
		rnShape tmp;
		tmp.kind = RN_SHAPE_HULL;
		tmp.n = n;
		memcpy( tmp.xz, poly, sizeof( float ) * 2 * n );
		float d = shapeDist( &tmp, s->cx, s->cz ) - s->r;
		return d > 0.0f ? d : 0.0f;
	}
	return polyPolyDist( poly, n, s->xz, s->n );
}

// ------------------------------------------------------------------------------------------------
// Shape records
// ------------------------------------------------------------------------------------------------

static void shapeBounds( rnShape* s )
{
	if ( s->kind == RN_SHAPE_CYLINDER )
	{
		s->bmin[0] = s->cx - s->r;
		s->bmin[1] = s->cz - s->r;
		s->bmax[0] = s->cx + s->r;
		s->bmax[1] = s->cz + s->r;
		return;
	}
	s->bmin[0] = s->bmax[0] = s->xz[0];
	s->bmin[1] = s->bmax[1] = s->xz[1];
	for ( int i = 1; i < s->n; ++i )
	{
		s->bmin[0] = fminf( s->bmin[0], s->xz[2 * i] );
		s->bmax[0] = fmaxf( s->bmax[0], s->xz[2 * i] );
		s->bmin[1] = fminf( s->bmin[1], s->xz[2 * i + 1] );
		s->bmax[1] = fmaxf( s->bmax[1], s->xz[2 * i + 1] );
	}
}

// Hull from 3D points: the footprint hull and the vertical range. 0 or an error code.
static int hullShape( const float* p3, int n, rnShape* s )
{
	float pts[2 * RN_MAX_HULL_POINTS];
	float hull[2 * RN_MAX_HULL_POINTS + 2];
	s->ymin = FLT_MAX;
	s->ymax = -FLT_MAX;
	for ( int i = 0; i < n; ++i )
	{
		pts[2 * i] = p3[3 * i];
		pts[2 * i + 1] = p3[3 * i + 2];
		s->ymin = fminf( s->ymin, p3[3 * i + 1] );
		s->ymax = fmaxf( s->ymax, p3[3 * i + 1] );
	}
	int k = convexHull( pts, n, hull );
	if ( k < 3 )
		return RN_ERR_PARAM;
	float area = 0.0f;
	for ( int i = 0, j = k - 1; i < k; j = i++ )
		area += hull[2 * j] * hull[2 * i + 1] - hull[2 * i] * hull[2 * j + 1];
	if ( !( area > 1.0e-8f ) || !( s->ymax > s->ymin ) )
		return RN_ERR_PARAM;
	s->kind = RN_SHAPE_HULL;
	s->n = k;
	memcpy( s->xz, hull, sizeof( float ) * 2 * k );
	shapeBounds( s );
	return 0;
}

// Parses one shape record at rec (avail floats). Writes the shape and the record length. 0 or an error.
static int parseShape( const float* rec, int avail, rnShape* s, int* used )
{
	if ( avail < 1 )
		return RN_ERR_PARAM;
	int kind = recordInt( rec[0], RN_SHAPE_BOX, RN_SHAPE_HULL );
	if ( kind == RN_SHAPE_BOX )
	{
		// centre xyz, rotation xyzw, half extents xyz
		if ( avail < 11 )
			return RN_ERR_PARAM;
		if ( !allFinite( rec + 1, 10 ) )
			return RN_ERR_NONFINITE;
		if ( !inCoordRange( rec + 1, 3 ) || !inCoordRange( rec + 8, 3 ) )
			return RN_ERR_PARAM;
		const float* q = rec + 4;
		float norm = sqrtf( q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] );
		if ( !( fabsf( norm - 1.0f ) < 1.0e-2f ) )
			return RN_ERR_QUAT;
		float x = q[0] / norm, y = q[1] / norm, z = q[2] / norm, w = q[3] / norm;
		const float* h = rec + 8;
		if ( !( h[0] > 0.0f && h[1] > 0.0f && h[2] > 0.0f ) )
			return RN_ERR_PARAM;
		// Rotation matrix columns (x y z axes) from the quaternion.
		const float ax[3] = { 1 - 2 * ( y * y + z * z ), 2 * ( x * y + z * w ), 2 * ( x * z - y * w ) };
		const float ay[3] = { 2 * ( x * y - z * w ), 1 - 2 * ( x * x + z * z ), 2 * ( y * z + x * w ) };
		const float az[3] = { 2 * ( x * z + y * w ), 2 * ( y * z - x * w ), 1 - 2 * ( x * x + y * y ) };
		float corners[24];
		for ( int i = 0; i < 8; ++i )
		{
			float sx = ( i & 1 ) ? h[0] : -h[0];
			float sy = ( i & 2 ) ? h[1] : -h[1];
			float sz = ( i & 4 ) ? h[2] : -h[2];
			for ( int k = 0; k < 3; ++k )
				corners[3 * i + k] = rec[1 + k] + ax[k] * sx + ay[k] * sy + az[k] * sz;
		}
		*used = 11;
		return hullShape( corners, 8, s );
	}
	if ( kind == RN_SHAPE_CYLINDER )
	{
		// centre xyz, radius, half height (vertical axis)
		if ( avail < 6 )
			return RN_ERR_PARAM;
		if ( !allFinite( rec + 1, 5 ) )
			return RN_ERR_NONFINITE;
		if ( !inCoordRange( rec + 1, 5 ) || !( rec[4] > 0.0f ) || !( rec[5] > 0.0f ) )
			return RN_ERR_PARAM;
		s->kind = RN_SHAPE_CYLINDER;
		s->n = 0;
		s->cx = rec[1];
		s->cz = rec[3];
		s->r = rec[4];
		s->ymin = rec[2] - rec[5];
		s->ymax = rec[2] + rec[5];
		shapeBounds( s );
		*used = 6;
		return 0;
	}
	if ( kind == RN_SHAPE_HULL )
	{
		// point count, then xyz per point
		if ( avail < 2 )
			return RN_ERR_PARAM;
		int n = recordInt( rec[1], 3, RN_MAX_HULL_POINTS );
		if ( n < 0 )
			return isfinite( rec[1] ) && rec[1] > RN_MAX_HULL_POINTS ? RN_ERR_LIMIT : RN_ERR_PARAM;
		if ( avail < 2 + 3 * n )
			return RN_ERR_PARAM;
		if ( !allFinite( rec + 2, 3 * n ) )
			return RN_ERR_NONFINITE;
		if ( !inCoordRange( rec + 2, 3 * n ) )
			return RN_ERR_PARAM;
		*used = 2 + 3 * n;
		return hullShape( rec + 2, n, s );
	}
	return RN_ERR_PARAM;
}

// ------------------------------------------------------------------------------------------------
// Lifetime and invalidation
// ------------------------------------------------------------------------------------------------

static void freeClass( rnClass* k )
{
	dtFreeNavMeshQuery( k->query );
	dtFreeNavMesh( k->nav );
	free( k->tileVersion );
	memset( k, 0, sizeof( *k ) );
}

static void freeTileFloor( rnTile* t )
{
	rcFreeCompactHeightfield( t->chf );
	free( t->walk );
	free( t->spanCell );
	free( t->seed );
	t->chf = NULL;
	t->walk = NULL;
	t->spanCell = NULL;
	t->seed = NULL;
	t->built = 0;
}

// A tile's own area (x, z) and its padded area (the heightfield, border included).
static void tileRect( const rnNavmesh* m, int tx, int tz, float pad, float* bmin, float* bmax )
{
	bmin[0] = m->cfg.worldMin[0] + tx * m->tileSize - pad;
	bmin[1] = m->cfg.worldMin[1] + tz * m->tileSize - pad;
	bmax[0] = m->cfg.worldMin[0] + ( tx + 1 ) * m->tileSize + pad;
	bmax[1] = m->cfg.worldMin[1] + ( tz + 1 ) * m->tileSize + pad;
}

static int rectsOverlap( const float* amin, const float* amax, const float* bmin, const float* bmax )
{
	return amin[0] <= bmax[0] && amax[0] >= bmin[0] && amin[1] <= bmax[1] && amax[1] >= bmin[1];
}

// Marks the tiles whose padded area overlaps the rectangle (x, z) as changed; with `floor`, also drops their
// heightfields and recomputes whether they hold floor.
static void touchTiles( rnNavmesh* m, const float* rmin, const float* rmax, int floor )
{
	const float pad = m->border * m->cfg.cs;
	++m->version;
	for ( int tz = 0; tz < m->tilesZ; ++tz )
	{
		for ( int tx = 0; tx < m->tilesX; ++tx )
		{
			float bmin[2], bmax[2];
			tileRect( m, tx, tz, pad, bmin, bmax );
			if ( !rectsOverlap( bmin, bmax, rmin, rmax ) )
				continue;
			rnTile* t = &m->tiles[tx + tz * m->tilesX];
			t->version = m->version;
			if ( !floor )
				continue;
			freeTileFloor( t );
			tileRect( m, tx, tz, 0.0f, bmin, bmax );
			t->hasFloor = 0;
			for ( int f = 0; f < RN_MAX_FLOORS && !t->hasFloor; ++f )
			{
				const rnFloor* p = &m->floors[f];
				const float pmin[2] = { p->bmin[0], p->bmin[2] }, pmax[2] = { p->bmax[0], p->bmax[2] };
				t->hasFloor = p->used && rectsOverlap( bmin, bmax, pmin, pmax );
			}
		}
	}
}

// config: cellSize, cellHeight, agentHeight, agentClimb, maxSlopeDeg, radiusStep, radiusMax, clearanceMargin,
// edgeMaxError (cells), edgeMaxLen (m, 0 = none), detailSampleDist (m, >= cellSize), detailSampleMaxError (m),
// partition (0 watershed, 1 monotone, 2 layers), minRegionArea (cells), tileCells, world min x z, world max x z.
// Returns a handle (>= 1) or an error.
RN_API int rn_create( const float* config, int count )
{
	if ( config == NULL || count != RN_CONFIG_FLOATS )
		return RN_ERR_PARAM;
	if ( !allFinite( config, RN_CONFIG_FLOATS ) )
		return RN_ERR_NONFINITE;
	rnConfig c;
	c.cs = config[0];
	c.ch = config[1];
	c.agentHeight = config[2];
	c.agentClimb = config[3];
	c.maxSlope = config[4];
	c.radiusStep = config[5];
	c.radiusMax = config[6];
	c.margin = config[7];
	c.edgeMaxError = config[8];
	c.edgeMaxLen = config[9];
	c.detailSampleDist = config[10];
	c.detailSampleMaxError = config[11];
	c.partition = recordInt( config[12], 0, 2 );
	c.minRegionArea = recordInt( config[13], 0, 1 << 20 );
	c.tileCells = recordInt( config[14], 16, 1024 );
	c.worldMin[0] = config[15];
	c.worldMin[1] = config[16];
	c.worldMax[0] = config[17];
	c.worldMax[1] = config[18];
	if ( !( c.cs >= 0.005f && c.cs <= 1.0f ) || !( c.ch >= 0.005f && c.ch <= 1.0f ) )
		return RN_ERR_PARAM;
	if ( !( c.agentHeight >= 2.0f * c.ch && c.agentHeight <= 20.0f ) || !( c.agentClimb >= 0.0f && c.agentClimb < c.agentHeight ) )
		return RN_ERR_PARAM;
	// Compact spans store their clearance in 8 bits (rcCompactSpan::h, clamped at 255 cells): a taller headroom
	// connects no cells, and the whole floor would read as edges.
	if ( ceilf( c.agentHeight / c.ch ) > 255.0f )
		return RN_ERR_PARAM;
	if ( !( c.maxSlope >= 0.0f && c.maxSlope < 90.0f ) )
		return RN_ERR_PARAM;
	if ( !( c.radiusStep >= 0.001f && c.radiusMax > 0.0f && c.radiusMax <= RN_MAX_RADIUS ) )
		return RN_ERR_PARAM;
	if ( !( c.margin >= 0.0f && c.margin <= 1.0f ) || !( c.edgeMaxError >= 0.0f && c.edgeMaxError <= 10.0f ) )
		return RN_ERR_PARAM;
	// A detail sample distance of 0 is documented upstream as "no sampling", but rcBuildPolyMeshDetail then
	// never fills the polygon hull and triangulateHull loops until memory runs out: at least a cell is required.
	if ( !( c.edgeMaxLen >= 0.0f && c.edgeMaxLen <= 1000.0f ) || !( c.detailSampleDist >= c.cs && c.detailSampleDist <= 100.0f ) )
		return RN_ERR_PARAM;
	if ( !( c.detailSampleMaxError >= 0.0f && c.detailSampleMaxError <= 100.0f ) || c.partition < 0 || c.minRegionArea < 0 || c.tileCells < 0 )
		return RN_ERR_PARAM;
	if ( !inCoordRange( c.worldMin, 2 ) || !inCoordRange( c.worldMax, 2 ) || !( c.worldMax[0] > c.worldMin[0] && c.worldMax[1] > c.worldMin[1] ) )
		return RN_ERR_PARAM;
	// Border cells around each tile: the clearance classification of a tile's cells sees every floor edge and
	// obstacle within radiusMax + margin, and the padded edge (where the heightfield ends) stays further away.
	const int border = (int)ceilf( ( c.radiusMax + c.margin ) / c.cs ) + 3;
	const float tileSize = c.tileCells * c.cs;
	const double tilesX = ceil( ( c.worldMax[0] - c.worldMin[0] ) / tileSize ), tilesZ = ceil( ( c.worldMax[1] - c.worldMin[1] ) / tileSize );
	const double padded = (double)( c.tileCells + 2 * border );
	if ( tilesX * tilesZ > RN_MAX_TILES || padded * padded > RN_MAX_CELLS )
		return RN_ERR_LIMIT;
	int slot = -1;
	for ( int i = 0; i < RN_MAX_NAVMESHES; ++i )
	{
		if ( g_meshes[i] == NULL )
		{
			slot = i;
			break;
		}
	}
	if ( slot < 0 )
		return RN_ERR_LIMIT;
	rnNavmesh* m = (rnNavmesh*)calloc( 1, sizeof( rnNavmesh ) );
	if ( m == NULL )
		return RN_ERR_MEMORY;
	m->cfg = c;
	m->tilesX = (int)tilesX;
	m->tilesZ = (int)tilesZ;
	m->border = border;
	m->tileSize = tileSize;
	m->version = 1;
	m->tiles = (rnTile*)calloc( m->tilesX * m->tilesZ, sizeof( rnTile ) );
	if ( m->tiles == NULL )
	{
		free( m );
		return RN_ERR_MEMORY;
	}
	for ( int i = 0; i < m->tilesX * m->tilesZ; ++i )
		m->tiles[i].version = 1;
	g_meshes[slot] = m;
	return slot + 1;
}

RN_API int rn_destroy( int handle )
{
	rnNavmesh* m = meshOf( handle );
	if ( m == NULL )
		return RN_ERR_HANDLE;
	for ( int i = 0; i < RN_MAX_CLASSES; ++i )
		freeClass( &m->classes[i] );
	for ( int i = 0; i < m->tilesX * m->tilesZ; ++i )
		freeTileFloor( &m->tiles[i] );
	free( m->tiles );
	for ( int i = 0; i < RN_MAX_OBSTACLES; ++i )
		free( m->obstacles[i].shapes );
	for ( int i = 0; i < RN_MAX_FLOORS; ++i )
	{
		free( m->floors[i].verts );
		free( m->floors[i].tris );
	}
	free( m );
	g_meshes[handle - 1] = NULL;
	return 0;
}

static void floorRect2( const rnFloor* p, float* rmin, float* rmax )
{
	rmin[0] = p->bmin[0];
	rmin[1] = p->bmin[2];
	rmax[0] = p->bmax[0];
	rmax[1] = p->bmax[2];
}

// Sets (adds or replaces) floor piece `slot`: nverts xyz vertices (inside the world bounds) and ntris index
// triples. 0 or an error; nothing changes on error. The tiles the old and new piece overlap are rebuilt.
RN_API int rn_set_floor( int handle, int slot, const float* verts, int nverts, const int* tris, int ntris )
{
	rnNavmesh* m = meshOf( handle );
	if ( m == NULL || slot < 0 || slot >= RN_MAX_FLOORS )
		return RN_ERR_HANDLE;
	if ( nverts < 1 || ntris < 1 || verts == NULL || tris == NULL )
		return RN_ERR_PARAM;
	if ( nverts > RN_MAX_FLOOR_VERTS || ntris > RN_MAX_FLOOR_TRIS )
		return RN_ERR_LIMIT;
	if ( !allFinite( verts, 3 * nverts ) )
		return RN_ERR_NONFINITE;
	if ( !inCoordRange( verts, 3 * nverts ) )
		return RN_ERR_PARAM;
	for ( int i = 0; i < nverts; ++i )
	{
		const float* v = verts + 3 * i;
		if ( v[0] < m->cfg.worldMin[0] || v[0] > m->cfg.worldMax[0] || v[2] < m->cfg.worldMin[1] || v[2] > m->cfg.worldMax[1] )
			return RN_ERR_PARAM;
	}
	for ( int i = 0; i < 3 * ntris; ++i )
	{
		if ( tris[i] < 0 || tris[i] >= nverts )
			return RN_ERR_PARAM;
	}
	float* v = (float*)malloc( sizeof( float ) * 3 * nverts );
	int* t = (int*)malloc( sizeof( int ) * 3 * ntris );
	if ( v == NULL || t == NULL )
	{
		free( v );
		free( t );
		return RN_ERR_MEMORY;
	}
	memcpy( v, verts, sizeof( float ) * 3 * nverts );
	memcpy( t, tris, sizeof( int ) * 3 * ntris );
	rnFloor* p = &m->floors[slot];
	float omin[2], omax[2];
	const int had = p->used;
	if ( had )
		floorRect2( p, omin, omax );
	free( p->verts );
	free( p->tris );
	p->verts = v;
	p->tris = t;
	p->nverts = nverts;
	p->ntris = ntris;
	p->used = 1;
	rcCalcBounds( v, nverts, p->bmin, p->bmax );
	float rmin[2], rmax[2];
	floorRect2( p, rmin, rmax );
	if ( had )
		touchTiles( m, omin, omax, 1 );
	touchTiles( m, rmin, rmax, 1 );
	return 0;
}

RN_API int rn_remove_floor( int handle, int slot )
{
	rnNavmesh* m = meshOf( handle );
	if ( m == NULL || slot < 0 || slot >= RN_MAX_FLOORS || !m->floors[slot].used )
		return RN_ERR_HANDLE;
	rnFloor* p = &m->floors[slot];
	float rmin[2], rmax[2];
	floorRect2( p, rmin, rmax );
	free( p->verts );
	free( p->tris );
	memset( p, 0, sizeof( *p ) );
	touchTiles( m, rmin, rmax, 1 );
	return 0;
}

// Marks the tiles an obstacle's footprint can affect (its bounds grown by the largest clearance).
static void touchObstacle( rnNavmesh* m, const rnObstacle* o )
{
	const float reach = m->cfg.radiusMax + m->cfg.margin + m->cfg.cs;
	const float rmin[2] = { o->bmin[0] - reach, o->bmin[1] - reach }, rmax[2] = { o->bmax[0] + reach, o->bmax[1] + reach };
	touchTiles( m, rmin, rmax, 0 );
}

// Sets (adds or replaces) obstacle `slot` from shape records (see parseShape): box [1, cx cy cz, qx qy qz qw,
// hx hy hz], cylinder [2, cx cy cz, radius, halfHeight], hull [3, n, xyz * n]. 0 or an error; nothing
// changes on error.
RN_API int rn_set_obstacle( int handle, int slot, const float* records, int count )
{
	rnNavmesh* m = meshOf( handle );
	if ( m == NULL )
		return RN_ERR_HANDLE;
	if ( slot < 0 || slot >= RN_MAX_OBSTACLES )
		return RN_ERR_HANDLE;
	if ( records == NULL || count < 1 )
		return RN_ERR_PARAM;
	if ( count > RN_MAX_SHAPES * ( 2 + 3 * RN_MAX_HULL_POINTS ) )
		return RN_ERR_LIMIT;
	rnShape* shapes = (rnShape*)malloc( sizeof( rnShape ) * RN_MAX_SHAPES );
	if ( shapes == NULL )
		return RN_ERR_MEMORY;
	int n = 0, at = 0;
	while ( at < count )
	{
		if ( n == RN_MAX_SHAPES )
		{
			free( shapes );
			return RN_ERR_LIMIT;
		}
		int used = 0;
		int err = parseShape( records + at, count - at, &shapes[n], &used );
		if ( err )
		{
			free( shapes );
			return err;
		}
		at += used;
		++n;
	}
	rnObstacle* o = &m->obstacles[slot];
	if ( o->used )
		touchObstacle( m, o );
	free( o->shapes );
	o->shapes = shapes;
	o->nshapes = n;
	o->used = 1;
	o->bmin[0] = o->bmin[1] = FLT_MAX;
	o->bmax[0] = o->bmax[1] = -FLT_MAX;
	for ( int i = 0; i < n; ++i )
	{
		o->bmin[0] = fminf( o->bmin[0], shapes[i].bmin[0] );
		o->bmin[1] = fminf( o->bmin[1], shapes[i].bmin[1] );
		o->bmax[0] = fmaxf( o->bmax[0], shapes[i].bmax[0] );
		o->bmax[1] = fmaxf( o->bmax[1], shapes[i].bmax[1] );
	}
	touchObstacle( m, o );
	return 0;
}

RN_API int rn_remove_obstacle( int handle, int slot )
{
	rnNavmesh* m = meshOf( handle );
	if ( m == NULL || slot < 0 || slot >= RN_MAX_OBSTACLES )
		return RN_ERR_HANDLE;
	rnObstacle* o = &m->obstacles[slot];
	if ( !o->used )
		return RN_ERR_HANDLE;
	touchObstacle( m, o );
	free( o->shapes );
	memset( o, 0, sizeof( *o ) );
	return 0;
}

// ------------------------------------------------------------------------------------------------
// Build
// ------------------------------------------------------------------------------------------------

// Nearest floor edge per walkable span (dead reckoning: each span takes its neighbours' nearest edge point
// when it is nearer, in a forward and a backward raster pass, twice). An edge point is the centre of a span
// with a side that has no walkable neighbour; edges are located to within half a cell.
static void edgeSeeds( const rcCompactHeightfield& chf, const unsigned char* walk, float* seed )
{
	const int w = chf.width, h = chf.height;
	const float cs = chf.cs;
	for ( int z = 0; z < h; ++z )
	{
		for ( int x = 0; x < w; ++x )
		{
			const rcCompactCell& c = chf.cells[x + z * w];
			for ( int i = (int)c.index, ni = (int)( c.index + c.count ); i < ni; ++i )
			{
				seed[2 * i] = FLT_MAX;
				seed[2 * i + 1] = FLT_MAX;
				if ( !walk[i] )
					continue;
				const rcCompactSpan& s = chf.spans[i];
				for ( int dir = 0; dir < 4; ++dir )
				{
					int con = rcGetCon( s, dir );
					int open = 0;
					if ( con != RC_NOT_CONNECTED )
					{
						int nx = x + rcGetDirOffsetX( dir ), nz = z + rcGetDirOffsetY( dir );
						int ni2 = (int)chf.cells[nx + nz * w].index + con;
						open = walk[ni2];
					}
					if ( !open )
					{
						// The floor ends somewhere inside this cell (rasterisation gives a cell a span when the
						// floor covers any part of it, and none to the neighbour): the cell centre is within half
						// a cell of the true edge, which the clearance margin covers.
						seed[2 * i] = chf.bmin[0] + ( x + 0.5f ) * cs;
						seed[2 * i + 1] = chf.bmin[2] + ( z + 0.5f ) * cs;
						break;
					}
				}
			}
		}
	}
	// Neighbour offsets visited per pass: a direct direction, or a diagonal (first, then second direction).
	static const int forward[4][2] = { { 0, -1 }, { 3, -1 }, { 0, 3 }, { 3, 2 } };
	static const int backward[4][2] = { { 2, -1 }, { 1, -1 }, { 2, 1 }, { 1, 0 } };
	for ( int round = 0; round < 4; ++round )
	{
		const int back = round & 1;
		const int( *steps )[2] = back ? backward : forward;
		for ( int zi = 0; zi < h; ++zi )
		{
			const int z = back ? h - 1 - zi : zi;
			for ( int xi = 0; xi < w; ++xi )
			{
				const int x = back ? w - 1 - xi : xi;
				const rcCompactCell& c = chf.cells[x + z * w];
				const float px = chf.bmin[0] + ( x + 0.5f ) * cs, pz = chf.bmin[2] + ( z + 0.5f ) * cs;
				for ( int i = (int)c.index, ni = (int)( c.index + c.count ); i < ni; ++i )
				{
					if ( !walk[i] )
						continue;
					float bestX = seed[2 * i], bestZ = seed[2 * i + 1];
					float best = bestX == FLT_MAX ? FLT_MAX : ( bestX - px ) * ( bestX - px ) + ( bestZ - pz ) * ( bestZ - pz );
					for ( int k = 0; k < 4; ++k )
					{
						const rcCompactSpan* s = &chf.spans[i];
						int cx = x, cz = z, j = i;
						int ok = 1;
						for ( int step = 0; step < 2 && ok; ++step )
						{
							int dir = steps[k][step];
							if ( dir < 0 )
								break;
							int con = rcGetCon( *s, dir );
							if ( con == RC_NOT_CONNECTED )
							{
								ok = 0;
								break;
							}
							cx += rcGetDirOffsetX( dir );
							cz += rcGetDirOffsetY( dir );
							j = (int)chf.cells[cx + cz * w].index + con;
							s = &chf.spans[j];
							if ( !walk[j] )
								ok = 0;
						}
						if ( !ok || seed[2 * j] == FLT_MAX )
							continue;
						float sx = seed[2 * j], sz = seed[2 * j + 1];
						float d = ( sx - px ) * ( sx - px ) + ( sz - pz ) * ( sz - pz );
						if ( d < best )
						{
							best = d;
							bestX = sx;
							bestZ = sz;
						}
					}
					seed[2 * i] = bestX;
					seed[2 * i + 1] = bestZ;
				}
			}
		}
	}
}


class rnContext : public rcContext
{
public:
	rnContext() : rcContext( false ) {}
};

// Rasterises the floor pieces overlapping tile t's padded area into its compact heightfield and edge field.
// 0 or an error (nothing kept).
static int buildTileFloor( rnNavmesh* m, int ti )
{
	const rnConfig* c = &m->cfg;
	rnTile* t = &m->tiles[ti];
	freeTileFloor( t );
	const int tx = ti % m->tilesX, tz = ti / m->tilesX;
	float rmin[2], rmax[2];
	tileRect( m, tx, tz, m->border * c->cs, rmin, rmax );
	float ymin = FLT_MAX, ymax = -FLT_MAX;
	for ( int f = 0; f < RN_MAX_FLOORS; ++f )
	{
		const rnFloor* p = &m->floors[f];
		float pmin[2], pmax[2];
		if ( !p->used )
			continue;
		floorRect2( p, pmin, pmax );
		if ( !rectsOverlap( rmin, rmax, pmin, pmax ) )
			continue;
		ymin = fminf( ymin, p->bmin[1] );
		ymax = fmaxf( ymax, p->bmax[1] );
	}
	t->built = 1;
	if ( ymin > ymax )
		return 0;
	const float bmin[3] = { rmin[0], ymin - c->ch, rmin[1] }, bmax[3] = { rmax[0], ymax + c->agentHeight, rmax[1] };
	if ( ( bmax[1] - bmin[1] ) / c->ch > 8000.0f )
	{
		t->built = 0;
		return RN_ERR_LIMIT;
	}
	const int size = c->tileCells + 2 * m->border;
	const int walkableHeight = (int)ceilf( c->agentHeight / c->ch );
	const int walkableClimb = (int)floorf( c->agentClimb / c->ch );
	rnContext ctx;
	int err = 0;
	rcHeightfield* hf = rcAllocHeightfield();
	rcCompactHeightfield* chf = rcAllocCompactHeightfield();
	unsigned char* triAreas = NULL;
	if ( hf == NULL || chf == NULL || !rcCreateHeightfield( &ctx, *hf, size, size, bmin, bmax, c->cs, c->ch ) )
	{
		err = RN_ERR_MEMORY;
		goto done;
	}
	for ( int f = 0; f < RN_MAX_FLOORS; ++f )
	{
		const rnFloor* p = &m->floors[f];
		float pmin[2], pmax[2];
		if ( !p->used )
			continue;
		floorRect2( p, pmin, pmax );
		if ( !rectsOverlap( rmin, rmax, pmin, pmax ) )
			continue;
		triAreas = (unsigned char*)calloc( p->ntris, 1 );
		if ( triAreas == NULL )
		{
			err = RN_ERR_MEMORY;
			goto done;
		}
		rcMarkWalkableTriangles( &ctx, c->maxSlope, p->verts, p->nverts, p->tris, p->ntris, triAreas );
		if ( !rcRasterizeTriangles( &ctx, p->verts, p->nverts, p->tris, triAreas, p->ntris, *hf, walkableClimb ) )
		{
			err = RN_ERR_MEMORY;
			goto done;
		}
		free( triAreas );
		triAreas = NULL;
	}
	rcFilterLowHangingWalkableObstacles( &ctx, walkableClimb, *hf );
	rcFilterLedgeSpans( &ctx, walkableHeight, walkableClimb, *hf );
	rcFilterWalkableLowHeightSpans( &ctx, walkableHeight, *hf );
	if ( !rcBuildCompactHeightfield( &ctx, walkableHeight, walkableClimb, *hf, *chf ) )
	{
		err = RN_ERR_MEMORY;
		goto done;
	}
	{
		const int nspans = chf->spanCount;
		const int alloc = nspans > 0 ? nspans : 1;
		t->walk = (unsigned char*)malloc( alloc );
		t->spanCell = (int*)malloc( sizeof( int ) * alloc );
		t->seed = (float*)malloc( sizeof( float ) * 2 * alloc );
		if ( t->walk == NULL || t->spanCell == NULL || t->seed == NULL )
		{
			err = RN_ERR_MEMORY;
			goto done;
		}
		for ( int z = 0; z < chf->height; ++z )
		{
			for ( int x = 0; x < chf->width; ++x )
			{
				const rcCompactCell& cell = chf->cells[x + z * chf->width];
				for ( int i = (int)cell.index, ni = (int)( cell.index + cell.count ); i < ni; ++i )
				{
					t->walk[i] = chf->areas[i] != RC_NULL_AREA ? 1 : 0;
					t->spanCell[i] = x + z * chf->width;
				}
			}
		}
		edgeSeeds( *chf, t->walk, t->seed );
	}
done:
	rcFreeHeightField( hf );
	free( triAreas );
	if ( err )
	{
		rcFreeCompactHeightfield( chf );
		freeTileFloor( t );
		return err;
	}
	t->chf = chf;
	return 0;
}

// Detour tile data for class k from tile ti's heightfield: floor cells at least radius + margin from every
// floor edge and obstacle are RN_AREA_CLEAR; cells nearer than that to exactly one obstacle (their clearance
// without it is enough) are RN_AREA_OWNED, split into regions per obstacle; the rest are dropped. *data is
// NULL when the tile has no polygon. Adds the stage times to m->stats. 0 or an error.
static int buildClassTile( rnNavmesh* m, const rnClass* k, int ti, unsigned char** data, int* dataSize )
{
	const rnConfig* c = &m->cfg;
	const rnTile* tile = &m->tiles[ti];
	rcCompactHeightfield* chf = tile->chf;
	*data = NULL;
	*dataSize = 0;
	if ( chf == NULL )
		return 0;
	const float radius = k->index * c->radiusStep;
	const float need = radius + c->margin;
	const double t0 = emscripten_get_now();
	rnContext ctx;
	const int nspans = chf->spanCount;
	const int alloc = nspans > 0 ? nspans : 1;
	const int w = chf->width, h = chf->height;
	const float cs = chf->cs;
	int err = 0;
	float* d1 = (float*)malloc( sizeof( float ) * alloc );
	float* d2 = (float*)malloc( sizeof( float ) * alloc );
	signed char* o1 = (signed char*)malloc( alloc );
	unsigned char* keys = (unsigned char*)malloc( alloc );
	unsigned short* newReg = (unsigned short*)calloc( alloc, sizeof( unsigned short ) );
	int* stack = (int*)malloc( sizeof( int ) * alloc );
	unsigned char* regKey = (unsigned char*)calloc( RC_BORDER_REG, 1 );
	rcContourSet* cset = NULL;
	rcPolyMesh* pmesh = NULL;
	rcPolyMeshDetail* dmesh = NULL;
	unsigned short* polyFlags = NULL;
	int nregions = 0;
	double t1, t2, t3, t4, t5;
	if ( d1 == NULL || d2 == NULL || o1 == NULL || keys == NULL || newReg == NULL || stack == NULL || regKey == NULL )
	{
		err = RN_ERR_MEMORY;
		goto done;
	}
	for ( int i = 0; i < nspans; ++i )
	{
		const int x = tile->spanCell[i] % w, z = tile->spanCell[i] / w;
		const float px = chf->bmin[0] + ( x + 0.5f ) * cs, pz = chf->bmin[2] + ( z + 0.5f ) * cs;
		const float sx = tile->seed[2 * i], sz = tile->seed[2 * i + 1];
		d1[i] = sx == FLT_MAX ? FLT_MAX : sqrtf( ( sx - px ) * ( sx - px ) + ( sz - pz ) * ( sz - pz ) );
		d2[i] = FLT_MAX;
		o1[i] = -1;
	}
	{
		// Obstacles, one owner at a time over its window (its footprint bounds grown by the clearance that
		// matters): the owner's distance per span (nearest of its shapes), merged into the nearest blocker
		// (d1, o1; -1 a floor edge) and the nearest other blocker (d2). Each owner merges once per span, so d2 is
		// exact: when a new owner becomes nearest, the previous nearest is the best of the rest.
		const float reach = need + cs;
		for ( int oi = 0; oi < RN_MAX_OBSTACLES; ++oi )
		{
			const rnObstacle* o = &m->obstacles[oi];
			if ( !o->used )
				continue;
			int x0 = (int)floorf( ( o->bmin[0] - reach - chf->bmin[0] ) / cs ), x1 = (int)floorf( ( o->bmax[0] + reach - chf->bmin[0] ) / cs );
			int z0 = (int)floorf( ( o->bmin[1] - reach - chf->bmin[2] ) / cs ), z1 = (int)floorf( ( o->bmax[1] + reach - chf->bmin[2] ) / cs );
			x0 = x0 < 0 ? 0 : x0;
			z0 = z0 < 0 ? 0 : z0;
			x1 = x1 >= w ? w - 1 : x1;
			z1 = z1 >= h ? h - 1 : z1;
			for ( int z = z0; z <= z1; ++z )
			{
				for ( int x = x0; x <= x1; ++x )
				{
					const rcCompactCell& cell = chf->cells[x + z * w];
					const float px = chf->bmin[0] + ( x + 0.5f ) * cs, pz = chf->bmin[2] + ( z + 0.5f ) * cs;
					for ( int i = (int)cell.index, ni = (int)( cell.index + cell.count ); i < ni; ++i )
					{
						if ( !tile->walk[i] )
							continue;
						const float y = chf->bmin[1] + chf->spans[i].y * chf->ch;
						float d = FLT_MAX;
						for ( int si = 0; si < o->nshapes; ++si )
						{
							const rnShape* s = &o->shapes[si];
							if ( !shapeBlocksFloor( s, y, c ) )
								continue;
							float ds = shapeDist( s, px, pz );
							if ( ds < d )
								d = ds;
						}
						if ( d < d1[i] )
						{
							d2[i] = d1[i];
							d1[i] = d;
							o1[i] = (signed char)oi;
						}
						else if ( d < d2[i] )
						{
							d2[i] = d;
						}
					}
				}
			}
		}
	}
	for ( int i = 0; i < nspans; ++i )
	{
		keys[i] = 0;
		if ( !tile->walk[i] )
			chf->areas[i] = RC_NULL_AREA;
		else if ( d1[i] >= need )
			chf->areas[i] = RN_AREA_CLEAR;
		else if ( o1[i] >= 0 && d2[i] >= need )
		{
			chf->areas[i] = RN_AREA_OWNED;
			keys[i] = (unsigned char)( o1[i] + 1 );
		}
		else
			chf->areas[i] = RC_NULL_AREA;
	}
	t1 = emscripten_get_now();

	// Regions (by area; the border is painted as border regions), then split so each region has one owner:
	// connected spans of one partition region and one owner become one region.
	if ( c->partition == RN_PARTITION_WATERSHED )
	{
		if ( !rcBuildDistanceField( &ctx, *chf ) || !rcBuildRegions( &ctx, *chf, m->border, c->minRegionArea, 0 ) )
		{
			err = RN_ERR_MEMORY;
			goto done;
		}
	}
	else if ( c->partition == RN_PARTITION_MONOTONE )
	{
		if ( !rcBuildRegionsMonotone( &ctx, *chf, m->border, c->minRegionArea, 0 ) )
		{
			err = RN_ERR_MEMORY;
			goto done;
		}
	}
	else if ( !rcBuildLayerRegions( &ctx, *chf, m->border, c->minRegionArea ) )
	{
		err = RN_ERR_MEMORY;
		goto done;
	}
	for ( int i = 0; i < nspans; ++i )
	{
		const unsigned short reg = chf->spans[i].reg;
		if ( reg == 0 || ( reg & RC_BORDER_REG ) || newReg[i] != 0 )
			continue;
		if ( nregions + 1 >= RC_BORDER_REG )
		{
			err = RN_ERR_LIMIT;
			goto done;
		}
		const unsigned short id = (unsigned short)++nregions;
		const unsigned char key = keys[i];
		regKey[id] = key;
		int top = 0;
		stack[top++] = i;
		newReg[i] = id;
		while ( top > 0 )
		{
			const int si = stack[--top];
			const int x = tile->spanCell[si] % w, z = tile->spanCell[si] / w;
			const rcCompactSpan& s = chf->spans[si];
			for ( int dir = 0; dir < 4; ++dir )
			{
				const int con = rcGetCon( s, dir );
				if ( con == RC_NOT_CONNECTED )
					continue;
				const int nj = (int)chf->cells[( x + rcGetDirOffsetX( dir ) ) + ( z + rcGetDirOffsetY( dir ) ) * w].index + con;
				if ( newReg[nj] == 0 && chf->spans[nj].reg == reg && keys[nj] == key )
				{
					newReg[nj] = id;
					stack[top++] = nj;
				}
			}
		}
	}
	for ( int i = 0; i < nspans; ++i )
	{
		if ( !( chf->spans[i].reg & RC_BORDER_REG ) )
			chf->spans[i].reg = newReg[i];
	}
	chf->maxRegions = (unsigned short)( nregions + 1 );
	t2 = emscripten_get_now();

	cset = rcAllocContourSet();
	if ( cset == NULL || !rcBuildContours( &ctx, *chf, c->edgeMaxError, (int)( c->edgeMaxLen / cs ), *cset, RC_CONTOUR_TESS_WALL_EDGES ) )
	{
		err = RN_ERR_MEMORY;
		goto done;
	}
	t3 = emscripten_get_now();
	if ( cset->nconts > 0 )
	{
		pmesh = rcAllocPolyMesh();
		// rcBuildPolyMesh also fails past 0xfffe vertices.
		if ( pmesh == NULL || !rcBuildPolyMesh( &ctx, *cset, DT_VERTS_PER_POLYGON, *pmesh ) )
		{
			err = RN_ERR_BUILD;
			goto done;
		}
	}
	t4 = emscripten_get_now();
	if ( pmesh != NULL && pmesh->npolys > 0 )
	{
		if ( pmesh->npolys > ( 1 << ( 22 - dtIlog2( dtNextPow2( (unsigned int)( m->tilesX * m->tilesZ ) ) ) ) ) )
		{
			err = RN_ERR_LIMIT;
			goto done;
		}
		dmesh = rcAllocPolyMeshDetail();
		if ( dmesh == NULL || !rcBuildPolyMeshDetail( &ctx, *pmesh, *chf, c->detailSampleDist, c->detailSampleMaxError, *dmesh ) )
		{
			err = RN_ERR_BUILD;
			goto done;
		}
		polyFlags = (unsigned short*)malloc( sizeof( unsigned short ) * pmesh->npolys );
		if ( polyFlags == NULL )
		{
			err = RN_ERR_MEMORY;
			goto done;
		}
		for ( int i = 0; i < pmesh->npolys; ++i )
			polyFlags[i] = pmesh->regs[i] < RC_BORDER_REG ? regKey[pmesh->regs[i]] : 0;
		dtNavMeshCreateParams p;
		memset( &p, 0, sizeof( p ) );
		p.verts = pmesh->verts;
		p.vertCount = pmesh->nverts;
		p.polys = pmesh->polys;
		p.polyAreas = pmesh->areas;
		p.polyFlags = polyFlags;
		p.polyCount = pmesh->npolys;
		p.nvp = pmesh->nvp;
		p.detailMeshes = dmesh->meshes;
		p.detailVerts = dmesh->verts;
		p.detailVertsCount = dmesh->nverts;
		p.detailTris = dmesh->tris;
		p.detailTriCount = dmesh->ntris;
		p.walkableHeight = c->agentHeight;
		p.walkableRadius = radius;
		p.walkableClimb = c->agentClimb;
		p.tileX = ti % m->tilesX;
		p.tileY = ti / m->tilesX;
		p.tileLayer = 0;
		rcVcopy( p.bmin, pmesh->bmin );
		rcVcopy( p.bmax, pmesh->bmax );
		p.cs = c->cs;
		p.ch = c->ch;
		p.buildBvTree = true;
		if ( !dtCreateNavMeshData( &p, data, dataSize ) )
		{
			err = RN_ERR_BUILD;
			goto done;
		}
		m->stats[11] += (float)pmesh->npolys;
		m->stats[12] += (float)pmesh->nverts;
		m->stats[13] += (float)dmesh->ntris;
		m->stats[14] += (float)*dataSize;
	}
	t5 = emscripten_get_now();
	m->stats[2] += (float)( t1 - t0 );
	m->stats[3] += (float)( t2 - t1 );
	m->stats[4] += (float)( t3 - t2 );
	m->stats[5] += (float)( t4 - t3 );
	m->stats[6] += (float)( t5 - t4 );
	m->stats[9] += (float)nspans;
	m->stats[10] += (float)nregions;

done:
	free( d1 );
	free( d2 );
	free( o1 );
	free( keys );
	free( newReg );
	free( stack );
	free( regKey );
	free( polyFlags );
	rcFreeContourSet( cset );
	rcFreePolyMesh( pmesh );
	rcFreePolyMeshDetail( dmesh );
	return err;
}

// Brings class k's tiles up to date: builds the stale tiles' heightfields, rebuilds the class tiles whose
// version changed, and removes tiles that no longer hold floor. 0 or an error (the class is then freed).
static int updateClass( rnNavmesh* m, rnClass* k )
{
	memset( m->stats, 0, sizeof( m->stats ) );
	m->stats[15] = k->index * m->cfg.radiusStep;
	for ( int ti = 0; ti < m->tilesX * m->tilesZ; ++ti )
		m->stats[8] += m->tiles[ti].hasFloor ? 1.0f : 0.0f;
	if ( k->builtVersion == m->version )
		return 0;
	const double t0 = emscripten_get_now();
	double floorMs = 0.0;
	int built = 0;
	for ( int ti = 0; ti < m->tilesX * m->tilesZ; ++ti )
	{
		const rnTile* t = &m->tiles[ti];
		if ( k->tileVersion[ti] == t->version )
			continue;
		const dtTileRef old = k->nav->getTileRefAt( ti % m->tilesX, ti / m->tilesX, 0 );
		if ( old != 0 )
			k->nav->removeTile( old, NULL, NULL );
		if ( t->hasFloor )
		{
			if ( !t->built )
			{
				const double f0 = emscripten_get_now();
				const int err = buildTileFloor( m, ti );
				floorMs += emscripten_get_now() - f0;
				if ( err )
					return err;
			}
			unsigned char* data = NULL;
			int size = 0;
			int err = buildClassTile( m, k, ti, &data, &size );
			if ( err )
				return err;
			if ( data != NULL && dtStatusFailed( k->nav->addTile( data, size, DT_TILE_FREE_DATA, 0, NULL ) ) )
			{
				dtFree( data );
				return RN_ERR_MEMORY;
			}
			++built;
		}
		k->tileVersion[ti] = t->version;
	}
	k->builtVersion = m->version;
	m->stats[0] = (float)( emscripten_get_now() - t0 );
	m->stats[1] = (float)floorMs;
	m->stats[7] = (float)built;
	return 0;
}

// The up-to-date class for a query radius (rounded up to a multiple of radiusStep); NULL with *err set.
static rnClass* classFor( rnNavmesh* m, float radius, int* err )
{
	*err = 0;
	if ( !isfinite( radius ) )
	{
		*err = RN_ERR_NONFINITE;
		return NULL;
	}
	if ( !( radius >= 0.0f && radius <= m->cfg.radiusMax ) )
	{
		*err = RN_ERR_PARAM;
		return NULL;
	}
	const int index = (int)ceilf( radius / m->cfg.radiusStep - 1.0e-4f );
	rnClass* k = NULL;
	for ( int i = 0; i < RN_MAX_CLASSES && k == NULL; ++i )
	{
		if ( m->classes[i].used && m->classes[i].index == index )
			k = &m->classes[i];
	}
	if ( k == NULL )
	{
		// A free slot, else the least recently used class.
		for ( int i = 0; i < RN_MAX_CLASSES; ++i )
		{
			if ( k == NULL || !m->classes[i].used || ( k->used && m->classes[i].lastUse < k->lastUse ) )
				k = &m->classes[i];
			if ( !k->used )
				break;
		}
		freeClass( k );
		const int ntiles = m->tilesX * m->tilesZ;
		dtNavMeshParams params;
		memset( &params, 0, sizeof( params ) );
		params.orig[0] = m->cfg.worldMin[0];
		params.orig[2] = m->cfg.worldMin[1];
		params.tileWidth = m->tileSize;
		params.tileHeight = m->tileSize;
		params.maxTiles = ntiles;
		params.maxPolys = 1 << ( 22 - dtIlog2( dtNextPow2( (unsigned int)ntiles ) ) );
		k->nav = dtAllocNavMesh();
		k->query = dtAllocNavMeshQuery();
		k->tileVersion = (unsigned int*)calloc( ntiles, sizeof( unsigned int ) );
		if ( k->nav == NULL || k->query == NULL || k->tileVersion == NULL || dtStatusFailed( k->nav->init( &params ) ) ||
			 dtStatusFailed( k->query->init( k->nav, RN_QUERY_NODES ) ) )
		{
			freeClass( k );
			*err = RN_ERR_MEMORY;
			return NULL;
		}
		k->used = 1;
		k->index = index;
	}
	k->lastUse = ++m->clock;
	*err = updateClass( m, k );
	if ( *err )
	{
		freeClass( k );
		return NULL;
	}
	return k;
}

// Brings the class for `radius` up to date (queries do this themselves) and copies this update's statistics
// (all zero but the tile counts and radius when nothing was stale) into stats (RN_STATS_FLOATS): total ms, floor ms, classify ms, regions ms, contours ms, polygons ms,
// detail+Detour ms, tiles built, tiles with floor, spans, regions, then over the tiles built: polygons,
// vertices, detail triangles, Detour data bytes; and the class radius.
RN_API int rn_build( int handle, float radius, float* stats )
{
	rnNavmesh* m = meshOf( handle );
	if ( m == NULL )
		return RN_ERR_HANDLE;
	int err = 0;
	if ( classFor( m, radius, &err ) == NULL )
		return err;
	if ( stats != NULL )
		memcpy( stats, m->stats, sizeof( m->stats ) );
	return 0;
}

// ------------------------------------------------------------------------------------------------
// Queries
// ------------------------------------------------------------------------------------------------

// Admits clear polygons, and the ignored obstacle's own polygons.
class rnFilter : public dtQueryFilter
{
public:
	int ignore; // owner slot + 1, or 0
	explicit rnFilter( int ig ) : ignore( ig ) {}
	bool passFilter( const dtPolyRef /*ref*/, const dtMeshTile* /*tile*/, const dtPoly* poly ) const override
	{
		const int area = poly->getArea();
		return area == RN_AREA_CLEAR || ( ignore != 0 && area == RN_AREA_OWNED && poly->flags == ignore );
	}
};

// Common query preconditions; returns the class (built) or NULL with *err set.
static rnClass* queryArgs( rnNavmesh* m, float radius, int ignore, float snapH, float snapV, int* err )
{
	*err = 0;
	if ( m == NULL )
	{
		*err = RN_ERR_HANDLE;
		return NULL;
	}
	if ( !isfinite( snapH ) || !isfinite( snapV ) )
	{
		*err = RN_ERR_NONFINITE;
		return NULL;
	}
	if ( ignore < -1 || ignore >= RN_MAX_OBSTACLES || !( snapH > 0.0f && snapH <= 1000.0f && snapV > 0.0f && snapV <= 1000.0f ) )
	{
		*err = RN_ERR_PARAM;
		return NULL;
	}
	return classFor( m, radius, err );
}

static int pointArgs( const float* p, int n )
{
	if ( p == NULL )
		return RN_ERR_PARAM;
	if ( !allFinite( p, n ) )
		return RN_ERR_NONFINITE;
	if ( !inCoordRange( p, n ) )
		return RN_ERR_PARAM;
	return 0;
}

// A point counts as over the admitted mesh when its nearest admitted point is within 1 mm (planar): Detour's
// inside test is strict, so a point exactly on a polygon edge (a tile border) would otherwise not count.
#define RN_ON_MESH 1.0e-3f
#define RN_ON_MESH_SQR 1.0e-6f
static int overMesh( const float* query, const float* nearest, bool over )
{
	return over || dtVdist2DSqr( query, nearest ) <= RN_ON_MESH_SQR;
}

// Nearest admitted point per query point: out 4 floats each (x y z, flag: 0 none within the snap extents,
// 1 snapped, 2 the point lies over the polygon). Returns how many were found, or an error.
RN_API int rn_nearest( int handle, const float* points, int count, float radius, int ignore, float snapH, float snapV, float* out )
{
	rnNavmesh* m = meshOf( handle );
	int err = 0;
	if ( count < 0 || out == NULL )
		return m == NULL ? RN_ERR_HANDLE : RN_ERR_PARAM;
	if ( count > RN_MAX_BATCH )
		return RN_ERR_LIMIT;
	if ( m != NULL && ( err = pointArgs( points, 3 * count ) ) != 0 )
		return err;
	rnClass* k = queryArgs( m, radius, ignore, snapH, snapV, &err );
	if ( k == NULL )
		return err;
	rnFilter filter( ignore + 1 );
	const float ext[3] = { snapH, snapV, snapH };
	int found = 0;
	for ( int i = 0; i < count; ++i )
	{
		float* o = out + 4 * i;
		o[0] = o[1] = o[2] = o[3] = 0.0f;
		if ( k->query == NULL )
			continue;
		dtPolyRef ref = 0;
		bool over = false;
		float pt[3];
		k->query->findNearestPoly( points + 3 * i, ext, &filter, &ref, pt, &over );
		if ( ref == 0 )
			continue;
		dtVcopy( o, pt );
		o[3] = overMesh( points + 3 * i, pt, over ) ? 2.0f : 1.0f;
		++found;
	}
	return found;
}

// Path from `from` to `to` (in: from xyz, to xyz). out: RN_PATH_HEADER floats then up to maxPoints xyz:
// [status, points, start xyz, end xyz, length, polygons, 0, 0], status 0 success (the target lies over the
// admitted mesh, within the vertical snap extent, and is reached), 1 partial (the path ends at the reachable
// point nearest the target: a target off the admitted mesh, another island, or a corridor too long), 2 failed
// (no admitted polygon near the start).
// Returns the point count, or an error.
RN_API int rn_find_path( int handle, const float* in, float radius, int ignore, float snapH, float snapV, float* out, int maxPoints )
{
	rnNavmesh* m = meshOf( handle );
	int err = 0;
	if ( m == NULL )
		return RN_ERR_HANDLE;
	if ( out == NULL || maxPoints < 2 || maxPoints > RN_MAX_STRAIGHT )
		return RN_ERR_PARAM;
	if ( ( err = pointArgs( in, 6 ) ) != 0 )
		return err;
	const rnClass* k = queryArgs( m, radius, ignore, snapH, snapV, &err );
	if ( k == NULL )
		return err;
	memset( out, 0, sizeof( float ) * RN_PATH_HEADER );
	out[0] = 2.0f;
	if ( k->query == NULL )
		return 0;
	const dtNavMeshQuery* q = k->query;
	rnFilter filter( ignore + 1 );
	const float ext[3] = { snapH, snapV, snapH };
	dtPolyRef startRef = 0, endRef = 0;
	float start[3], end[3];
	q->findNearestPoly( in, ext, &filter, &startRef, start, NULL );
	if ( startRef == 0 )
		return 0;
	bool endOver = false;
	q->findNearestPoly( in + 3, ext, &filter, &endRef, end, &endOver );
	const int snappedEnd = endRef != 0 && overMesh( in + 3, end, endOver );
	if ( endRef == 0 )
	{
		// The target is off the admitted mesh: aim at the admitted polygon nearest it anywhere, so the path
		// ends at the reachable point nearest the target. The search box covers the world from the target
		// (Detour visits every tile coordinate the box spans).
		const float far[3] = { fmaxf( fabsf( in[3] - m->cfg.worldMin[0] ), fabsf( in[3] - m->cfg.worldMax[0] ) ) + 1.0f, 2.0f * RN_MAX_COORD,
							   fmaxf( fabsf( in[5] - m->cfg.worldMin[1] ), fabsf( in[5] - m->cfg.worldMax[1] ) ) + 1.0f };
		q->findNearestPoly( in + 3, far, &filter, &endRef, end, NULL );
		if ( endRef == 0 )
			return 0;
	}
	static dtPolyRef polys[RN_MAX_PATH_POLYS];
	int npolys = 0;
	dtStatus st = q->findPath( startRef, endRef, start, end, &filter, polys, &npolys, RN_MAX_PATH_POLYS );
	if ( dtStatusFailed( st ) || npolys == 0 )
		return 0;
	int complete = snappedEnd && polys[npolys - 1] == endRef && !dtStatusDetail( st, DT_PARTIAL_RESULT ) && !dtStatusDetail( st, DT_BUFFER_TOO_SMALL );
	if ( polys[npolys - 1] != endRef )
		q->closestPointOnPoly( polys[npolys - 1], end, end, NULL );
	static unsigned char flags[RN_MAX_STRAIGHT];
	static dtPolyRef refs[RN_MAX_STRAIGHT];
	int n = 0;
	st = q->findStraightPath( start, end, polys, npolys, out + RN_PATH_HEADER, flags, refs, &n, maxPoints, 0 );
	if ( dtStatusFailed( st ) || n == 0 )
		return 0;
	if ( dtStatusDetail( st, DT_BUFFER_TOO_SMALL ) )
		complete = 0;
	float length = 0.0f;
	for ( int i = 1; i < n; ++i )
		length += dtVdist( out + RN_PATH_HEADER + 3 * ( i - 1 ), out + RN_PATH_HEADER + 3 * i );
	out[0] = complete ? 0.0f : 1.0f;
	out[1] = (float)n;
	dtVcopy( out + 2, start );
	dtVcopy( out + 5, out + RN_PATH_HEADER + 3 * ( n - 1 ) );
	out[8] = length;
	out[9] = (float)npolys;
	return n;
}

// Casts sa -> sb (one polyline segment) from *ref, a polygon within RN_ON_MESH of sa. Detour walks from the start
// polygon only if the segment crosses it (2D); otherwise it reports t = 0 with no polygon visited. A start that
// counts as on the mesh (overMesh) can lie up to RN_ON_MESH outside its polygon, so the cast is then retried from
// the other admitted polygons within that distance whose surface there is within `climb` of *ref's (the same
// floor: the cast is 2D, so a floor above or below must not take it over), nearest first, and *ref becomes the
// one the segment crosses. When none does, the segment leaves the mesh at its start: hit->pathCount stays 0 and
// hit->hitNormal is the wall normal (Detour's convention) of the edge of *ref nearest sa. Returns 0 with Detour's
// status in *st, RN_ERR_STATE when Detour fails, or RN_ERR_LIMIT when more polygons than the candidate buffer lie
// in the search box.
static int castSegment( const dtNavMeshQuery* q, const dtQueryFilter* filter, float climb, dtPolyRef* ref, const float* sa,
						const float* sb, dtRaycastHit* hit, dtStatus* st )
{
	*st = q->raycast( *ref, sa, sb, filter, 0, hit );
	if ( dtStatusFailed( *st ) )
		return RN_ERR_STATE;
	if ( hit->pathCount > 0 )
		return 0;
	float on[3];
	if ( dtStatusFailed( q->closestPointOnPoly( *ref, sa, on, NULL ) ) )
		return RN_ERR_STATE;
	const float center[3] = { sa[0], on[1], sa[2] };
	const float box[3] = { RN_ON_MESH, climb, RN_ON_MESH };
	dtPolyRef cand[32];
	float dist[32];
	int n = 0;
	const dtStatus qs = q->queryPolygons( center, box, filter, cand, &n, 32 );
	if ( dtStatusFailed( qs ) )
		return RN_ERR_STATE;
	if ( dtStatusDetail( qs, DT_BUFFER_TOO_SMALL ) )
		return RN_ERR_LIMIT;
	int kept = 0;
	for ( int i = 0; i < n; ++i )
	{
		if ( cand[i] == *ref )
			continue;
		float cp[3];
		if ( dtStatusFailed( q->closestPointOnPoly( cand[i], sa, cp, NULL ) ) )
			return RN_ERR_STATE;
		const float d = dtVdist2DSqr( sa, cp );
		if ( d > RN_ON_MESH_SQR || fabsf( cp[1] - on[1] ) > climb )
			continue;
		// Insertion by distance; equal distances keep Detour's order (deterministic).
		int j = kept++;
		for ( ; j > 0 && dist[j - 1] > d; --j )
		{
			cand[j] = cand[j - 1];
			dist[j] = dist[j - 1];
		}
		cand[j] = cand[i];
		dist[j] = d;
	}
	for ( int i = 0; i < kept; ++i )
	{
		*st = q->raycast( cand[i], sa, sb, filter, 0, hit );
		if ( dtStatusFailed( *st ) )
			return RN_ERR_STATE;
		if ( hit->pathCount > 0 )
		{
			*ref = cand[i];
			return 0;
		}
	}
	const dtMeshTile* tile = NULL;
	const dtPoly* poly = NULL;
	q->getAttachedNavMesh()->getTileAndPolyByRefUnsafe( *ref, &tile, &poly );
	float best = FLT_MAX;
	for ( int i = 0, nv = poly->vertCount; i < nv; ++i )
	{
		const float* va = &tile->verts[poly->verts[i] * 3];
		const float* vb = &tile->verts[poly->verts[( i + 1 ) % nv] * 3];
		float u;
		const float d = dtDistancePtSegSqr2D( sa, va, vb, u );
		if ( d < best )
		{
			best = d;
			dtVset( hit->hitNormal, vb[2] - va[2], 0.0f, va[0] - vb[0] );
		}
	}
	dtVnormalize( hit->hitNormal );
	hit->t = 0.0f;
	return 0;
}

// Casts the polyline points[0..count) along the admitted mesh, segment by segment. out (7 floats): [segment,
// t, hit xyz, normal x z]; segment -1 when every segment is clear, -2 when the first point is not over an
// admitted polygon within the snap extents (out[2..4] then hold the nearest admitted point and t the planar
// distance to it, or t = -1 when there is none), else the first blocked segment with the hit parameter t.
RN_API int rn_raycast( int handle, const float* points, int count, float radius, int ignore, float snapH, float snapV, float* out )
{
	rnNavmesh* m = meshOf( handle );
	int err = 0;
	if ( m == NULL )
		return RN_ERR_HANDLE;
	if ( out == NULL || count < 2 )
		return RN_ERR_PARAM;
	if ( count > RN_MAX_BATCH )
		return RN_ERR_LIMIT;
	if ( ( err = pointArgs( points, 3 * count ) ) != 0 )
		return err;
	const rnClass* k = queryArgs( m, radius, ignore, snapH, snapV, &err );
	if ( k == NULL )
		return err;
	memset( out, 0, sizeof( float ) * 7 );
	out[0] = -2.0f;
	out[1] = -1.0f;
	if ( k->query == NULL )
		return 0;
	const dtNavMeshQuery* q = k->query;
	rnFilter filter( ignore + 1 );
	const float ext[3] = { snapH, snapV, snapH };
	dtPolyRef ref = 0;
	bool over = false;
	float pt[3];
	q->findNearestPoly( points, ext, &filter, &ref, pt, &over );
	if ( ref == 0 )
		return 0;
	if ( !overMesh( points, pt, over ) )
	{
		dtVcopy( out + 2, pt );
		out[1] = sqrtf( dtVdist2DSqr( pt, points ) );
		return 0;
	}
	static dtPolyRef visited[RN_MAX_PATH_POLYS];
	for ( int i = 0; i + 1 < count; ++i )
	{
		dtRaycastHit hit;
		memset( &hit, 0, sizeof( hit ) );
		hit.path = visited;
		hit.maxPath = RN_MAX_PATH_POLYS;
		const float* a = points + 3 * i;
		const float* b = a + 3;
		if ( a[0] == b[0] && a[2] == b[2] )
			continue; // no planar extent: the cast is 2D, so it stays where the previous segment ended
		// Upstream limitation: a ray lying exactly on a tile border line reports a false hit where it passes a
		// tile corner (external links cover parts of the shared edge). Such a segment is cast 0.1 mm to the
		// positive side of the border (far below the cell size); any other segment is cast as given.
		float sa[3], sb[3];
		dtVcopy( sa, a );
		dtVcopy( sb, b );
		int shifted = 0;
		for ( int axis = 0; axis < 3; axis += 2 )
		{
			const float origin = m->cfg.worldMin[axis / 2];
			const float ka = ( a[axis] - origin ) / m->tileSize, kb = ( b[axis] - origin ) / m->tileSize;
			if ( fabsf( ka - roundf( ka ) ) * m->tileSize < 1.0e-5f && fabsf( kb - roundf( kb ) ) * m->tileSize < 1.0e-5f && roundf( ka ) == roundf( kb ) )
			{
				sa[axis] += 1.0e-4f;
				sb[axis] += 1.0e-4f;
				shifted = 1;
			}
		}
		if ( shifted )
		{
			// The shifted start may lie in the polygon across the border.
			const float near[3] = { m->cfg.cs, snapV, m->cfg.cs };
			dtPolyRef across = 0;
			q->findNearestPoly( sa, near, &filter, &across, NULL, NULL );
			if ( across != 0 )
				ref = across;
		}
		// Same floor: within the agent's climb (plus a cell height, the surface's quantisation) of the start polygon.
		dtStatus st = 0;
		if ( ( err = castSegment( q, &filter, m->cfg.agentClimb + m->cfg.ch, &ref, sa, sb, &hit, &st ) ) != 0 )
			return err;
		if ( hit.t != FLT_MAX || dtStatusDetail( st, DT_BUFFER_TOO_SMALL ) )
		{
			const float t = hit.t == FLT_MAX ? 0.0f : hit.t;
			out[0] = (float)i;
			out[1] = t;
			dtVlerp( out + 2, a, b, t );
			out[5] = hit.hitNormal[0];
			out[6] = hit.hitNormal[2];
			return 0;
		}
		ref = visited[hit.pathCount - 1];
	}
	out[0] = -1.0f;
	out[1] = 1.0f;
	dtVcopy( out + 2, points + 3 * ( count - 1 ) );
	return 0;
}

static unsigned int g_rng;

static float rngFloat()
{
	// xorshift32: deterministic for a given seed.
	g_rng ^= g_rng << 13;
	g_rng ^= g_rng >> 17;
	g_rng ^= g_rng << 5;
	return (float)( g_rng >> 8 ) * ( 1.0f / 16777216.0f );
}

// Up to `count` random admitted points reachable from the polygon nearest `center` and within `maxRadius`
// (planar) of it, from a seeded generator (same seed and mesh: same points). out xyz each. Returns how many.
RN_API int rn_random( int handle, const float* center, float maxRadius, int count, unsigned int seed, float radius, int ignore, float snapH, float snapV, float* out )
{
	rnNavmesh* m = meshOf( handle );
	int err = 0;
	if ( m == NULL )
		return RN_ERR_HANDLE;
	if ( out == NULL || count < 0 )
		return RN_ERR_PARAM;
	if ( count > RN_MAX_BATCH )
		return RN_ERR_LIMIT;
	if ( ( err = pointArgs( center, 3 ) ) != 0 )
		return err;
	if ( !isfinite( maxRadius ) )
		return RN_ERR_NONFINITE;
	if ( !( maxRadius > 0.0f && maxRadius <= RN_MAX_COORD ) )
		return RN_ERR_PARAM;
	rnClass* k = queryArgs( m, radius, ignore, snapH, snapV, &err );
	if ( k == NULL )
		return err;
	if ( k->query == NULL )
		return 0;
	rnFilter filter( ignore + 1 );
	const float ext[3] = { snapH, snapV, snapH };
	dtPolyRef startRef = 0;
	float start[3];
	k->query->findNearestPoly( center, ext, &filter, &startRef, start, NULL );
	if ( startRef == 0 )
		return 0;
	g_rng = seed != 0 ? seed : 0x9e3779b9u;
	int found = 0;
	// Detour picks among polygons touching the circle, so a point may fall outside it: rejected and redrawn,
	// a bounded number of times per point.
	for ( int i = 0; i < count; ++i )
	{
		for ( int attempt = 0; attempt < 32; ++attempt )
		{
			dtPolyRef ref = 0;
			float pt[3];
			if ( dtStatusFailed( k->query->findRandomPointAroundCircle( startRef, start, maxRadius, &filter, rngFloat, &ref, pt ) ) || ref == 0 )
				break;
			if ( dtVdist2DSqr( pt, center ) <= maxRadius * maxRadius )
			{
				dtVcopy( out + 3 * found, pt );
				++found;
				break;
			}
		}
	}
	return found;
}

// The walkable floor span under (x, y, z): in the tile containing the point (its heightfield built if needed),
// the span of the point's cell whose floor is nearest y within the agent's climb (plus a cell height). Returns
// the span (and *tile), RN_NO_SPAN when none, or an RN_ERR_* code (a tile heightfield failed to build).
static int spanAt( rnNavmesh* m, const float* p, const rnTile** tile )
{
	const float fx = floorf( ( p[0] - m->cfg.worldMin[0] ) / m->tileSize ), fz = floorf( ( p[2] - m->cfg.worldMin[1] ) / m->tileSize );
	if ( fx < 0.0f || fz < 0.0f || fx >= (float)m->tilesX || fz >= (float)m->tilesZ )
		return RN_NO_SPAN;
	const int ti = (int)fx + (int)fz * m->tilesX;
	const rnTile* t = &m->tiles[ti];
	if ( !t->hasFloor )
		return RN_NO_SPAN;
	if ( !t->built )
	{
		const int err = buildTileFloor( m, ti );
		if ( err )
			return err;
	}
	const rcCompactHeightfield* chf = t->chf;
	if ( chf == NULL )
		return RN_NO_SPAN;
	int x = (int)floorf( ( p[0] - chf->bmin[0] ) / chf->cs ), z = (int)floorf( ( p[2] - chf->bmin[2] ) / chf->cs );
	// A point on the tile's far edge belongs to the cell inside.
	x = x < 0 ? 0 : ( x >= chf->width ? chf->width - 1 : x );
	z = z < 0 ? 0 : ( z >= chf->height ? chf->height - 1 : z );
	const rcCompactCell& cell = chf->cells[x + z * chf->width];
	int best = RN_NO_SPAN;
	float bestDy = m->cfg.agentClimb + chf->ch;
	for ( int i = (int)cell.index, ni = (int)( cell.index + cell.count ); i < ni; ++i )
	{
		if ( !t->walk[i] )
			continue;
		const float dy = fabsf( chf->bmin[1] + chf->spans[i].y * chf->ch - p[1] );
		if ( dy <= bestDy )
		{
			bestDy = dy;
			best = i;
		}
	}
	*tile = t;
	return best;
}

// Distance per point to the nearest floor edge or obstacle (other than `ignore`): out 2 floats each
// [distance, owner] (owner -1 a floor edge, -2 the point is not over walkable floor: distance 0). Floor
// edges are located as edgeSeeds describes, up to radiusMax + margin away (a tile's border reach): a floor
// edge further away reports that reach. Obstacle distances are exact. Returns count, or an error.
RN_API int rn_wall_distance( int handle, const float* points, int count, int ignore, float* out )
{
	rnNavmesh* m = meshOf( handle );
	if ( m == NULL )
		return RN_ERR_HANDLE;
	if ( out == NULL || count < 0 || ignore < -1 || ignore >= RN_MAX_OBSTACLES )
		return RN_ERR_PARAM;
	if ( count > RN_MAX_BATCH )
		return RN_ERR_LIMIT;
	int err = pointArgs( points, 3 * count );
	if ( err )
		return err;
	const float reach = m->cfg.radiusMax + m->cfg.margin;
	for ( int i = 0; i < count; ++i )
	{
		const float* p = points + 3 * i;
		float* o = out + 2 * i;
		const rnTile* t = NULL;
		const int s = spanAt( m, p, &t );
		if ( s == RN_NO_SPAN )
		{
			o[0] = 0.0f;
			o[1] = -2.0f;
			continue;
		}
		if ( s < 0 )
			return s;
		float best = reach;
		int owner = -1;
		if ( t->seed[2 * s] != FLT_MAX )
		{
			const float dx = t->seed[2 * s] - p[0], dz = t->seed[2 * s + 1] - p[2];
			best = fminf( reach, sqrtf( dx * dx + dz * dz ) );
		}
		const float y = t->chf->bmin[1] + t->chf->spans[s].y * t->chf->ch;
		for ( int oi = 0; oi < RN_MAX_OBSTACLES; ++oi )
		{
			const rnObstacle* ob = &m->obstacles[oi];
			if ( !ob->used || oi == ignore )
				continue;
			for ( int si = 0; si < ob->nshapes; ++si )
			{
				if ( !shapeBlocksFloor( &ob->shapes[si], y, &m->cfg ) )
					continue;
				const float d = shapeDist( &ob->shapes[si], p[0], p[2] );
				if ( d < best )
				{
					best = d;
					owner = oi;
				}
			}
		}
		o[0] = best;
		o[1] = (float)owner;
	}
	return count;
}

// Whether an upright box (in: centre xyz, yaw, half extents xyz, margin) stands on walkable floor and clear
// of every obstacle other than `ignore` by more than margin. Returns 0 clear, 1 not on walkable floor (part
// of its footprint has no walkable floor within the climb of its base, or lies within margin of a floor
// edge), 2 obstacle (out[0] its slot), or an error.
RN_API int rn_box_clear( int handle, const float* in, int ignore, float* out )
{
	rnNavmesh* m = meshOf( handle );
	if ( m == NULL )
		return RN_ERR_HANDLE;
	if ( in == NULL || out == NULL || ignore < -1 || ignore >= RN_MAX_OBSTACLES )
		return RN_ERR_PARAM;
	if ( !allFinite( in, 8 ) )
		return RN_ERR_NONFINITE;
	// The margin is measured against floor edges up to the tile border reach (see rn_wall_distance).
	if ( !inCoordRange( in, 8 ) || !( in[4] > 0.0f && in[5] > 0.0f && in[6] > 0.0f ) || !( in[7] >= 0.0f && in[7] <= m->cfg.radiusMax + m->cfg.margin ) )
		return RN_ERR_PARAM;
	out[0] = -1.0f;
	const float cy = cosf( in[3] ), sy = sinf( in[3] );
	// A yaw about +Y maps local (x, z) to (x cos + z sin, -x sin + z cos).
	float poly[8];
	for ( int k = 0; k < 4; ++k )
	{
		const float lx = ( k == 0 || k == 3 ) ? -in[4] : in[4];
		const float lz = ( k < 2 ) ? -in[6] : in[6];
		poly[2 * k] = in[0] + lx * cy + lz * sy;
		poly[2 * k + 1] = in[2] - lx * sy + lz * cy;
	}
	const float base = in[1] - in[5], top = in[1] + in[5], margin = in[7];
	for ( int oi = 0; oi < RN_MAX_OBSTACLES; ++oi )
	{
		const rnObstacle* ob = &m->obstacles[oi];
		if ( !ob->used || oi == ignore )
			continue;
		for ( int si = 0; si < ob->nshapes; ++si )
		{
			const rnShape* s = &ob->shapes[si];
			if ( !( s->ymin < top && s->ymax > base ) )
				continue;
			if ( polyShapeDist( poly, 4, s ) <= margin )
			{
				out[0] = (float)oi;
				return 2;
			}
		}
	}
	// The footprint sampled no more than half a cell apart, edges included.
	const float cs = m->cfg.cs;
	const double nxd = ceil( 2.0 * in[4] / ( 0.5 * cs ) ) + 1, nzd = ceil( 2.0 * in[6] / ( 0.5 * cs ) ) + 1;
	if ( nxd * nzd > (double)RN_MAX_CELLS )
		return RN_ERR_LIMIT;
	const int nx = (int)nxd, nz = (int)nzd;
	for ( int iz = 0; iz < nz; ++iz )
	{
		for ( int ix = 0; ix < nx; ++ix )
		{
			const float lx = -in[4] + 2.0f * in[4] * ix / ( nx - 1 ), lz = -in[6] + 2.0f * in[6] * iz / ( nz - 1 );
			const float p[3] = { in[0] + lx * cy + lz * sy, base, in[2] - lx * sy + lz * cy };
			const rnTile* t = NULL;
			const int s = spanAt( m, p, &t );
			if ( s == RN_NO_SPAN )
				return 1;
			if ( s < 0 )
				return s;
			if ( margin > 0.0f && t->seed[2 * s] != FLT_MAX )
			{
				const float dx = t->seed[2 * s] - p[0], dz = t->seed[2 * s + 1] - p[2];
				if ( dx * dx + dz * dz <= margin * margin )
					return 1;
			}
		}
	}
	return 0;
}

// The class mesh for `radius` as polygons of every tile (display, tests): per polygon [area, flags, n, xyz * n]. Returns
// the floats needed (writes only when they fit in max), or an error.
RN_API int rn_export( int handle, float radius, float* out, int max )
{
	rnNavmesh* m = meshOf( handle );
	if ( m == NULL )
		return RN_ERR_HANDLE;
	if ( max < 0 || ( max > 0 && out == NULL ) )
		return RN_ERR_PARAM;
	int err = 0;
	const rnClass* k = classFor( m, radius, &err );
	if ( k == NULL )
		return err;
	const dtNavMesh* nav = k->nav;
	int need = 0;
	for ( int ti = 0; ti < nav->getMaxTiles(); ++ti )
	{
		const dtMeshTile* tile = nav->getTile( ti );
		if ( tile == NULL || tile->header == NULL )
			continue;
		for ( int i = 0; i < tile->header->polyCount; ++i )
			need += 3 + 3 * tile->polys[i].vertCount;
	}
	if ( need > max )
		return need;
	int at = 0;
	for ( int ti = 0; ti < nav->getMaxTiles(); ++ti )
	{
		const dtMeshTile* tile = nav->getTile( ti );
		if ( tile == NULL || tile->header == NULL )
			continue;
		for ( int i = 0; i < tile->header->polyCount; ++i )
		{
			const dtPoly* p = &tile->polys[i];
			out[at++] = (float)p->getArea();
			out[at++] = (float)p->flags;
			out[at++] = (float)p->vertCount;
			for ( int v = 0; v < p->vertCount; ++v )
			{
				dtVcopy( out + at, &tile->verts[3 * p->verts[v]] );
				at += 3;
			}
		}
	}
	return need;
}
