#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "libslic3r/Point.hpp"
#include "libslic3r/TriangleMesh.hpp"

namespace Slic3r {

// Fillets, chamfers or coves the edges of a triangle mesh.
//
// A slicer only has triangles, there is no CAD notion of "the edge between these two faces".
// The edges are therefore recovered from the mesh (a run of mesh edges that follow one another
// without a sharp turn and whose two neighbouring facets meet at a sharp angle) and the shaping
// is done by subtracting a cutter with the right cross section swept along the edge.
// Where three filleted edges meet in a corner, the corner is rounded into a piece of a sphere.
// An inside (concave) edge is filled instead: the same sweep, joined to the mesh.
namespace EdgeFillet {

struct SharpEdge
{
    // End points, in the coordinate system of the mesh.
    Vec3d a{Vec3d::Zero()};
    Vec3d b{Vec3d::Zero()};
    // Outward unit normals of the two faces meeting at the edge.
    Vec3d n1{Vec3d::UnitX()};
    Vec3d n2{Vec3d::UnitY()};
    // Angle between the two normals in radians: 0 is flat, PI/2 is a box edge.
    double angle{0.};
    // Convex edges stick out of the body and are cut away, the others are inside edges and are filled.
    bool convex{true};

    // How far the narrower of the two faces reaches away from the edge. A profile that
    // needs more room than this runs off the face and eats into whatever is behind it.
    double max_setback{0.};

    // A curved edge, such as the rim of a cylinder: the vertices it runs through and the normals
    // of the two faces along every piece between them (one more piece than vertices less one
    // when the edge closes on itself). Empty for a straight edge, which a, b, n1 and n2 describe
    // in full; for a curved one those hold its two ends and the faces at its start.
    std::vector<Vec3d> path;
    std::vector<Vec3d> path_n1;
    std::vector<Vec3d> path_n2;
    // The edge is a loop, its last vertex is joined to the first.
    bool closed{false};

    bool curved() const { return path.size() > 2; }
    // The vertices of the edge in order, the first one repeated at the end of a loop.
    std::vector<Vec3d> polyline() const
    {
        if (!curved())
            return {a, b};
        std::vector<Vec3d> out = path;
        if (closed)
            out.push_back(path.front());
        return out;
    }
    double length() const
    {
        const std::vector<Vec3d> pts = polyline();
        double len = 0.;
        for (size_t i = 0; i + 1 < pts.size(); ++i)
            len += (pts[i + 1] - pts[i]).norm();
        return len;
    }
};

// A point the body comes to, whose tip can be cut off on its own. Two kinds:
// a corner, where three outside edges meet like on a box, and a pointed tip, where the surface
// falls away on all sides without three such edges: the apex of a cone or of a pyramid.
struct Corner
{
    Vec3d p{Vec3d::Zero()};
    // Corner only: unit directions of the three edges, pointing away from the corner.
    std::array<Vec3d, 3> dirs{Vec3d::UnitX(), Vec3d::UnitY(), Vec3d::UnitZ()};
    // Length of the shortest edge of the mesh running into the point: a cut cannot reach further.
    double max_reach{0.};

    // A pointed tip instead of a corner.
    bool pointed{false};
    // From the point into the body, down the middle. Set for both kinds.
    Vec3d axis{Vec3d::UnitZ()};
    // Pointed tip only: cosine of the angle between the axis and the surface line furthest from it,
    // that is of the half opening angle of the narrowest round cone the tip fits in.
    double cos_opening{1.};
};

enum class Profile {
    Fillet,  // size is the radius
    Chamfer, // size is the distance the chamfer reaches along each face
    Cove,    // size is the radius of a scoop centred on the edge itself
};

// How the cut grows from nothing to its full size along a transition.
enum class Easing {
    Linear,
    Smooth, // no kink where the transition starts and where it ends
    Round,  // a quarter circle: steep at first, which gives the cut a rounded end
};

// What is done to one edge.
struct EdgeShape
{
    Profile profile{Profile::Fillet};
    // The radius of a fillet or of a cove, or the distance a chamfer reaches along the first
    // face (the one of n1).
    double size{2.};
    // Chamfer: the distance along the second face, 0 for the same as on the first.
    double size2{0.};
    // Chamfer: radius the two edges the chamfer makes are rounded with, 0 to leave them sharp.
    double smoothing{0.};
    // The size at the far end of the edge, 0 for the same as at its start. It changes evenly
    // from one to the other along the part of the edge that is cut.
    double end_size{0.};
    // How much of the edge is left alone at its start and at its end. Not for a loop.
    double inset_start{0.};
    double inset_end{0.};
    // The length over which the cut grows from nothing at its start, and shrinks to nothing at
    // its end. With 0 the cut ends in a flat face square to the edge. Not for a loop.
    double transition_start{0.};
    double transition_end{0.};
    Easing easing{Easing::Smooth};
    // Fillet: the steepest overhang the new surface may have, in degrees from `up`, so that it
    // prints without support. Where the arc would hang over further it carries on straight.
    // 0 for a plain arc.
    double max_overhang_deg{0.};
    // The direction the part is printed in, in the coordinates of the mesh.
    Vec3d up{Vec3d::UnitZ()};

    // The largest size anywhere along the edge, on the first and on the second face.
    double largest_size() const { return std::max(size, end_size); }
    double largest_size2() const { return size2 > 0. ? size2 * largest_size() / size : largest_size(); }
};

struct EdgeCut
{
    SharpEdge edge;
    EdgeShape shape;
};

struct CornerCut
{
    Corner  corner;
    double  size{2.};
    Profile profile{Profile::Fillet};
};

// An edge that has been shaped already: a strip of facets between two faces, where a fillet, a
// chamfer or a cove took the place of the edge the two faces would meet in. It is changed by
// making it sharp again and shaping the edge that gives like any other.
// It belongs to the mesh it was found on, as that mesh was then.
struct Blend
{
    // The edge the two faces meet in when carried on, as find_sharp_edges() gives one.
    SharpEdge edge;
    // The strip.
    std::vector<int> facets;
    // What the strip is now, and its size: the radius, or the distance along the face of
    // edge.n1, with size2 the one along the other face where that differs.
    Profile profile{Profile::Fillet};
    double  size{0.};
    double  size2{0.};
    // What takes the place of the strip to make the edge sharp: the two faces and the faces at
    // the ends of the strip, carried on to the edge. A facet names vertices of the mesh, or
    // with -1 - i the i-th of the points here. Empty where the tool cannot do that, such as
    // where the strip ends in another strip. Such a blend can only be made larger.
    std::vector<Vec3d>   patch_points;
    std::vector<Vec3i32> patch_facets;
    // The first this many of patch_facets are surface the part gains where the strip was.
    size_t patch_gained{0};
    // At an inside edge the faces at the ends of the strip give up a piece instead. These are
    // their facets, which go with the strip: the rest of patch_facets is what is left of them.
    std::vector<int> replaced;
    bool restorable() const { return !patch_facets.empty(); }
};

struct BlendCut
{
    Blend     blend;
    EdgeShape shape;
    // Only make the edge sharp again, `shape` is not looked at.
    bool remove_only{false};
};

// Sharp edges of the mesh, straight and curved, longest first.
// min_angle_deg: smallest angle between the face normals for an edge to count as sharp.
// min_length:    shorter edges are dropped.
std::vector<SharpEdge> find_sharp_edges(const indexed_triangle_set &its, double min_angle_deg = 30., double min_length = 0.5);

// How far along each face the profile reaches from the edge, for the given size.
double setback(const SharpEdge &edge, const EdgeShape &shape);

// An edge is normally cut along its whole length in one sweep. Where it goes around a bend
// that is tighter than the cut is wide (typically the end of an edge rounded earlier with a
// smaller radius), the cut cannot follow: the bend is left out, and the stretches on both
// sides of it are cut on their own, each carrying on straight through where the bend was.

// The new surface as cross sections, for drawing: one strip per stretch that is cut, with a
// section at every vertex along it. Each section runs from the face of n1 to the face of n2,
// two points for a chamfer, an arc for a fillet. Empty for an edge that cannot be shaped.
struct SectionStrip
{
    std::vector<std::vector<Vec3d>> sections;
    bool closed{false};
};
std::vector<SectionStrip> profile_strips(const SharpEdge &edge, const EdgeShape &shape, int segments = 16);

// The bodies that have to be subtracted from the mesh to shape the edge, one per stretch.
// For an inside edge they are what has to be joined to it.
// Empty for an edge that cannot be shaped (degenerate, zero size, nothing left of it to cut).
std::vector<indexed_triangle_set> make_cutters(const SharpEdge &edge, const EdgeShape &shape, int segments = 16);
// The same in one mesh, for drawing only: the bodies may overlap.
indexed_triangle_set make_cutter(const SharpEdge &edge, const EdgeShape &shape, int segments = 16);

// Corners of the mesh whose tip can be cut.
std::vector<Corner> find_corners(const indexed_triangle_set &its, double min_angle_deg = 30.);

// The body to subtract to cut the tip off a corner. `size` is how far the cut reaches along each
// of the three edges. A chamfer is a flat cut through the three points that far from the corner.
// A fillet is a dome: a piece of the sphere that touches the three edges in those points, so that
// the edges run into it smoothly and each face gets a rounded corner.
// For a pointed tip `size` is measured down its side. The chamfer is a flat cut square to the
// axis, the fillet a ball sitting in the tip and touching it all around, like a ball in a funnel.
// A cove is a ball of radius `size` around the point, for both kinds.
indexed_triangle_set make_corner_cutter(const Corner &corner, double size, Profile profile, int segments = 16);

// Whether the cuts for the given edges and corners can be built at this size, without making
// them. False with the reason in error (if given) when one of them cannot.
// `canceled`, if given, is asked now and then whether the answer is still wanted. Once it says
// it is not, false is returned with no reason.
bool check(const std::vector<EdgeCut> &edges, const std::vector<CornerCut> &corners, int segments = 16, std::string *error = nullptr,
           const std::function<bool()> &canceled = {});

// Shapes the given edges and corners of the mesh in place. On failure the mesh is left untouched,
// false is returned and error (if given) says why.
// This can take long on a large mesh. `canceled`, if given, is asked all along whether the cut
// is still wanted. Once it says it is not, the mesh is left untouched and false is returned with
// no error.
bool apply(indexed_triangle_set &its, const std::vector<EdgeCut> &edges, const std::vector<CornerCut> &corners = {}, int segments = 16,
           std::string *error = nullptr, const std::function<bool()> &canceled = {});

// The edges of the mesh that have been shaped already, see Blend.
std::vector<Blend> find_blends(const indexed_triangle_set &its, double min_angle_deg = 30.);

// The blend between the faces the two given facets lie in: whatever strip of surface runs from
// the one to the other. For what find_blends() does not take for a shaped edge by itself.
// False with the reason in error (if given) when there is none.
bool blend_between(const indexed_triangle_set &its, int facet_a, int facet_b, Blend &out, std::string *error = nullptr, double min_angle_deg = 30.);

// Whether the shape, given to the edge of the blend, takes in what the blend took: then the
// edge need not be made sharp first, which is the only way a blend that is not restorable changes.
bool takes_in(const Blend &blend, const EdgeShape &shape);

// Makes the edges of the given blends sharp again. They must all have been found on this mesh as
// it is now. On failure the mesh is left untouched and error (if given) says why.
bool restore_edges(indexed_triangle_set &its, const std::vector<Blend> &blends, std::string *error = nullptr);

// apply() for edges that have been shaped before as well: they are made sharp where their new
// shape does not take in the old one, and then shaped like the others.
bool apply(indexed_triangle_set &its, const std::vector<EdgeCut> &edges, const std::vector<CornerCut> &corners, const std::vector<BlendCut> &blends,
           int segments = 16, std::string *error = nullptr, const std::function<bool()> &canceled = {});

} // namespace EdgeFillet
} // namespace Slic3r
