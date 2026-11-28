// CGAL first, it does not get along with some of the names libslic3r defines.
#include <CGAL/Exact_predicates_exact_constructions_kernel.h>
#include <CGAL/Named_function_parameters.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Surface_mesh/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/corefinement.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/boost/graph/helpers.h>
#include <CGAL/number_utils.h>

#include "EdgeFillet.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "libslic3r/Exception.hpp"
#include "libslic3r/Geometry.hpp"
#include "libslic3r/I18N.hpp"
#include "libslic3r/Point.hpp"
#include "libslic3r/TriangleMesh.hpp"
#include "libslic3r/Triangulation.hpp"
#include "libslic3r/format.hpp"
#include "libslic3r/libslic3r.h"

namespace Slic3r {
namespace EdgeFillet {

namespace {

// The cutter sticks out of the body by this much, so that its faces never lie in the
// plane of a face of the body. Coplanar faces are what mesh booleans cope with worst.
constexpr double OUTSIDE_MARGIN = 0.05;
// The cutter is this much longer than the edge at both ends, for the same reason.
constexpr double END_MARGIN = 0.01;
// A cut that grows from nothing starts at this size: a section of no size at all would touch
// the body along the edge only, and a mesh boolean cannot tell on which side of it that is.
constexpr double MIN_CUT_SIZE = 0.02;
// Mesh edges that follow one another are one edge as long as they turn by less than 40 degrees.
const double COS_MAX_TURN = std::cos(Geometry::deg2rad(40.));

// One mesh edge shared by two facets that meet at a sharp angle.
struct Segment
{
    int    va{-1};
    int    vb{-1};
    Vec3d  n1{Vec3d::Zero()};
    Vec3d  n2{Vec3d::Zero()};
    double angle{0.};
    bool   convex{true};
    // The facets n1 and n2 belong to.
    int    f1{-1};
    int    f2{-1};
};

struct EdgeFaces
{
    // Face holding the edge as (lower vertex id -> higher vertex id), and the opposite one.
    int forward{-1};
    int backward{-1};
    int count{0};
};

uint64_t edge_key(int v0, int v1)
{
    const uint64_t lo = uint64_t(std::min(v0, v1));
    const uint64_t hi = uint64_t(std::max(v0, v1));
    return (lo << 32) | hi;
}

bool same_direction(const Vec3d &u, const Vec3d &v) { return u.dot(v) > 1. - 1e-4; }

bool same_faces(const Segment &s, const Segment &t)
{
    return (same_direction(s.n1, t.n1) && same_direction(s.n2, t.n2)) || (same_direction(s.n1, t.n2) && same_direction(s.n2, t.n1));
}

std::vector<Segment> sharp_segments(const indexed_triangle_set &its, double min_angle)
{
    const int num_faces = int(its.indices.size());

    // Face normals in double precision, zero for degenerate facets.
    std::vector<Vec3d> normals(num_faces, Vec3d::Zero());
    for (int f = 0; f < num_faces; ++f) {
        const stl_triangle_vertex_indices &face = its.indices[f];
        const Vec3d p0 = its.vertices[face[0]].cast<double>();
        const Vec3d p1 = its.vertices[face[1]].cast<double>();
        const Vec3d p2 = its.vertices[face[2]].cast<double>();
        const Vec3d n  = (p1 - p0).cross(p2 - p0);
        const double len = n.norm();
        if (len > 1e-12)
            normals[f] = n / len;
    }

    std::unordered_map<uint64_t, EdgeFaces> edges;
    edges.reserve(its.indices.size() * 3 / 2);
    for (int f = 0; f < num_faces; ++f) {
        const stl_triangle_vertex_indices &face = its.indices[f];
        for (int i = 0; i < 3; ++i) {
            const int v0 = face[i];
            const int v1 = face[(i + 1) % 3];
            if (v0 == v1)
                continue;
            EdgeFaces &ef = edges[edge_key(v0, v1)];
            ++ef.count;
            (v0 < v1 ? ef.forward : ef.backward) = f;
        }
    }

    std::vector<Segment> out;
    for (const auto &[key, ef] : edges) {
        // Only edges with exactly one facet on each side, wound consistently.
        if (ef.count != 2 || ef.forward < 0 || ef.backward < 0)
            continue;
        const Vec3d &n1 = normals[ef.forward];
        const Vec3d &n2 = normals[ef.backward];
        if (n1.isZero() || n2.isZero())
            continue;
        const double angle = std::acos(std::clamp(n1.dot(n2), -1., 1.));
        // Nearly folded back edges (knife edges) are of no use either.
        if (angle < min_angle || angle > PI - 0.05)
            continue;

        Segment s;
        s.va    = int(key >> 32);
        s.vb    = int(key & 0xffffffffu);
        s.n1    = n1;
        s.n2    = n2;
        s.angle = angle;
        s.f1    = ef.forward;
        s.f2    = ef.backward;
        // The forward face runs va -> vb counter clockwise seen from outside.
        const Vec3d dir = its.vertices[s.vb].cast<double>() - its.vertices[s.va].cast<double>();
        s.convex = n1.cross(n2).dot(dir) > 0.;
        out.emplace_back(s);
    }
    return out;
}

// CAD exports often contain triangles of zero area: three vertices in a row, the middle one
// sitting on the edge between the outer two. They carry no surface, but the mesh boolean
// refuses to work when one of them is in the way. Each is removed by splitting the triangle
// on the other side of its long edge at that middle vertex, which leaves the surface as it was.
void resolve_flat_triangles(indexed_triangle_set &its)
{
    auto directed_key = [](int from, int to) { return (uint64_t(uint32_t(from)) << 32) | uint64_t(uint32_t(to)); };

    // The longest side of a face (as the index of its first vertex) if the face is flat, else -1.
    auto flat_side = [&its](int f) {
        const stl_triangle_vertex_indices &face = its.indices[f];
        int    longest     = 0;
        double longest_len = 0.;
        for (int i = 0; i < 3; ++i) {
            const double len = (its.vertices[face[(i + 1) % 3]] - its.vertices[face[i]]).cast<double>().norm();
            if (len > longest_len) {
                longest_len = len;
                longest     = i;
            }
        }
        if (longest_len <= 0.)
            return -1;
        const Vec3d pa = its.vertices[face[longest]].cast<double>();
        const Vec3d pb = its.vertices[face[(longest + 1) % 3]].cast<double>();
        const Vec3d pm = its.vertices[face[(longest + 2) % 3]].cast<double>();
        if ((pb - pa).cross(pm - pa).norm() / longest_len > 1e-6)
            return -1;
        // The middle vertex has to be strictly between the other two.
        if ((pm - pa).norm() < 1e-9 || (pm - pb).norm() < 1e-9)
            return -1;
        return longest;
    };

    std::vector<int> todo;
    for (int f = 0; f < int(its.indices.size()); ++f)
        if (flat_side(f) >= 0)
            todo.push_back(f);
    if (todo.empty())
        return;

    // Which face has a given edge, in the direction it runs around that face. Built once and
    // kept up to date: on a mesh of a few hundred thousand faces building it is all the work.
    std::unordered_map<uint64_t, int> face_of_edge;
    face_of_edge.reserve(its.indices.size() * 3);
    auto enter = [&](int f) {
        for (int i = 0; i < 3; ++i)
            face_of_edge[directed_key(its.indices[f][i], its.indices[f][(i + 1) % 3])] = f;
    };
    auto leave = [&](int f) {
        for (int i = 0; i < 3; ++i)
            if (const auto it = face_of_edge.find(directed_key(its.indices[f][i], its.indices[f][(i + 1) % 3])); it != face_of_edge.end() && it->second == f)
                face_of_edge.erase(it);
    };
    for (int f = 0; f < int(its.indices.size()); ++f)
        enter(f);

    // Removing one flat triangle can turn up another, but not for ever.
    size_t budget = 20 * todo.size() + 100;
    while (!todo.empty() && budget-- > 0) {
        const int f = todo.back();
        todo.pop_back();
        const int longest = flat_side(f);
        if (longest < 0)
            continue;
        const stl_triangle_vertex_indices face = its.indices[f];
        const int a = face[longest];
        const int b = face[(longest + 1) % 3];
        const int m = face[(longest + 2) % 3];

        const auto it = face_of_edge.find(directed_key(b, a));
        if (it == face_of_edge.end() || it->second == f)
            continue;
        const int g = it->second;
        const stl_triangle_vertex_indices other = its.indices[g];
        int c = -1;
        for (int i = 0; i < 3; ++i)
            if (other[i] != a && other[i] != b)
                c = other[i];
        if (c < 0 || c == m)
            continue;

        leave(f);
        leave(g);
        its.indices[g] = stl_triangle_vertex_indices(b, m, c);
        its.indices[f] = stl_triangle_vertex_indices(m, a, c);
        enter(f);
        enter(g);
        todo.push_back(f);
        todo.push_back(g);
    }
}

// What face_reach() needs to remember which facets it has been to. It is asked many times for
// every edge of the mesh, so the facets are marked with the number of the question instead of
// being cleared for each one: clearing alone took minutes on a mesh of some hundred thousand facets.
struct FaceReachScratch
{
    std::vector<unsigned int> seen_at;
    unsigned int              question{0};
    std::vector<int>          queue;
};

// How far the flat face containing facet `seed` reaches from the point `origin` in the direction `into`.
double face_reach(const indexed_triangle_set &its, const std::vector<Vec3i32> &neighbors, int seed, const Vec3d &normal,
                  const Vec3d &origin, const Vec3d &into, FaceReachScratch &scratch)
{
    auto facet_normal = [&its](int f) {
        const stl_triangle_vertex_indices &face = its.indices[f];
        const Vec3d p0 = its.vertices[face[0]].cast<double>();
        return Vec3d((its.vertices[face[1]].cast<double>() - p0).cross(its.vertices[face[2]].cast<double>() - p0).normalized());
    };

    std::vector<unsigned int> &seen_at = scratch.seen_at;
    if (seen_at.size() != its.indices.size() || scratch.question == std::numeric_limits<unsigned int>::max()) {
        seen_at.assign(its.indices.size(), 0);
        scratch.question = 0;
    }
    const unsigned int question = ++scratch.question;

    double reach = 0.;
    std::vector<int> &queue = scratch.queue;
    queue.assign(1, seed);
    seen_at[seed] = question;
    while (!queue.empty()) {
        const int f = queue.back();
        queue.pop_back();
        for (int i = 0; i < 3; ++i) {
            reach = std::max(reach, (its.vertices[its.indices[f][i]].cast<double>() - origin).dot(into));
            const int n = neighbors[f][i];
            if (n >= 0 && seen_at[n] != question && same_direction(facet_normal(n), normal)) {
                seen_at[n] = question;
                queue.push_back(n);
            }
        }
    }
    return reach;
}

// Set the environment variable EDGE_FILLET_TRACE to have every stage of the work print how long
// it took to the terminal the program was started from.
class Trace
{
public:
    explicit Trace(const char *what) : m_what(what), m_start(std::chrono::steady_clock::now()) {}
    ~Trace() { step("done"); }
    void step(const char *stage, size_t count = 0)
    {
        static const bool enabled = std::getenv("EDGE_FILLET_TRACE") != nullptr;
        if (!enabled)
            return;
        const auto now = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[edge fillet] %s: %s", m_what, stage);
        if (count > 0)
            std::fprintf(stderr, " (%zu)", count);
        std::fprintf(stderr, " +%.3f s\n", std::chrono::duration<double>(now - m_last.value_or(m_start)).count());
        m_last = now;
    }

private:
    const char                                          *m_what;
    std::chrono::steady_clock::time_point                m_start;
    std::optional<std::chrono::steady_clock::time_point> m_last;
};

// The mesh booleans are done here, in exact arithmetic, instead of through MeshBoolean.
// Where two filleted edges meet, their surfaces touch along a line and their facets cross at
// next to no angle. MeshBoolean rounds the outcome of every operation to floating point, which
// folds the slivers found there over one another, and then refuses its own result as the input
// of the next operation. With exact coordinates nothing is rounded before the very end.
using ExactKernel = CGAL::Exact_predicates_exact_constructions_kernel;
using ExactMesh   = CGAL::Surface_mesh<ExactKernel::Point_3>;

bool to_exact(const indexed_triangle_set &its, ExactMesh &out)
{
    using VI = ExactMesh::Vertex_index;
    // Vertices no triangle uses would upset the boolean.
    std::vector<VI> index(its.vertices.size(), VI());
    for (const stl_triangle_vertex_indices &face : its.indices)
        for (int i = 0; i < 3; ++i)
            if (VI &vi = index[face[i]]; !vi.is_valid()) {
                const stl_vertex &v = its.vertices[face[i]];
                vi = out.add_vertex(ExactMesh::Point(double(v.x()), double(v.y()), double(v.z())));
            }
    for (const stl_triangle_vertex_indices &face : its.indices)
        if (!out.add_face(index[face[0]], index[face[1]], index[face[2]]).is_valid())
            return false; // not a proper closed surface
    return CGAL::is_closed(out);
}

indexed_triangle_set from_exact(const ExactMesh &mesh)
{
    indexed_triangle_set its;
    std::vector<int> index(mesh.num_vertices() + mesh.number_of_removed_vertices(), -1);
    for (const auto vi : mesh.vertices()) {
        index[size_t(vi)] = int(its.vertices.size());
        const auto &p = mesh.point(vi);
        its.vertices.emplace_back(float(CGAL::to_double(p.x())), float(CGAL::to_double(p.y())), float(CGAL::to_double(p.z())));
    }
    for (const auto face : mesh.faces()) {
        int corner = 0;
        stl_triangle_vertex_indices tri(-1, -1, -1);
        for (const auto vi : mesh.vertices_around_face(mesh.halfedge(face)))
            if (corner < 3)
                tri[corner++] = index[size_t(vi)];
        if (corner == 3)
            its.indices.emplace_back(tri);
    }
    return its;
}

// Thrown to give up work that is not wanted any more. Not a std::exception, so that what
// reports the failures of the library does not take it for one.
struct Canceled
{};

using CancelFn = std::function<bool()>;

void throw_if_canceled(const CancelFn &canceled)
{
    if (canceled && canceled())
        throw Canceled();
}

// Gives the library a way out of a boolean: it reports its progress here, all along.
struct CancelVisitor : CGAL::Polygon_mesh_processing::Corefinement::Default_visitor<ExactMesh>
{
    explicit CancelVisitor(const CancelFn &canceled) : canceled(&canceled) {}

    void progress_filtering_intersections(double) const { throw_if_canceled(*canceled); }
    void triangulating_faces_step() const { throw_if_canceled(*canceled); }
    void intersection_of_coplanar_faces_step() const { throw_if_canceled(*canceled); }
    void edge_face_intersections_step() const { throw_if_canceled(*canceled); }
    void start_building_output() const { throw_if_canceled(*canceled); }

    const CancelFn *canceled;
};

// a = a + b and a = a - b. False if the library cannot express the result. Both throw Canceled.
bool exact_union(ExactMesh &a, ExactMesh &b, const CancelFn &canceled)
{
    ExactMesh out;
    // Without this check a mesh that crosses itself where the cut goes can keep the library busy for ever.
    const auto params = CGAL::parameters::throw_on_self_intersection(true).visitor(CancelVisitor(canceled));
    if (!CGAL::Polygon_mesh_processing::corefine_and_compute_union(a, b, out, params, params))
        return false;
    a = std::move(out);
    return true;
}

bool exact_difference(ExactMesh &a, ExactMesh &b, const CancelFn &canceled)
{
    ExactMesh out;
    const auto params = CGAL::parameters::throw_on_self_intersection(true).visitor(CancelVisitor(canceled));
    if (!CGAL::Polygon_mesh_processing::corefine_and_compute_difference(a, b, out, params, params))
        return false;
    a = std::move(out);
    return true;
}

// Makes one vertex of every bunch of vertices closer together than `tolerance`. Only within a
// shell: two shells of the part that come that close to one another are not to be joined.
void weld_vertices(indexed_triangle_set &its, double tolerance)
{
    // The shell of every vertex, as the vertex that stands for it.
    std::vector<int> shell(its.vertices.size());
    std::iota(shell.begin(), shell.end(), 0);
    auto shell_of = [&shell](int v) {
        while (shell[v] != v)
            v = shell[v] = shell[shell[v]];
        return v;
    };
    for (const stl_triangle_vertex_indices &face : its.indices)
        for (int i = 1; i < 3; ++i)
            shell[shell_of(face[i])] = shell_of(face[0]);

    struct Cell
    {
        int64_t x, y, z;
        bool operator==(const Cell &o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct CellHash
    {
        size_t operator()(const Cell &c) const { return size_t(c.x * 73856093) ^ size_t(c.y * 19349663) ^ size_t(c.z * 83492791); }
    };
    auto cell_of = [tolerance](const Vec3d &p) {
        return Cell{int64_t(std::floor(p.x() / tolerance)), int64_t(std::floor(p.y() / tolerance)), int64_t(std::floor(p.z() / tolerance))};
    };

    std::unordered_map<Cell, std::vector<int>, CellHash> grid;
    std::vector<int> target(its.vertices.size());
    for (int v = 0; v < int(its.vertices.size()); ++v) {
        const Vec3d p    = its.vertices[v].cast<double>();
        const Cell  home = cell_of(p);
        int found = -1;
        for (int64_t dx = -1; dx <= 1 && found < 0; ++dx)
            for (int64_t dy = -1; dy <= 1 && found < 0; ++dy)
                for (int64_t dz = -1; dz <= 1 && found < 0; ++dz)
                    if (const auto it = grid.find(Cell{home.x + dx, home.y + dy, home.z + dz}); it != grid.end())
                        for (int other : it->second)
                            if (shell_of(other) == shell_of(v) && (its.vertices[other].cast<double>() - p).norm() < tolerance) {
                                found = other;
                                break;
                            }
        target[v] = found < 0 ? v : found;
        if (found < 0)
            grid[home].push_back(v);
    }
    for (stl_triangle_vertex_indices &face : its.indices)
        for (int i = 0; i < 3; ++i)
            face[i] = target[face[i]];
    its_remove_degenerate_faces(its);
    its_compactify_vertices(its);
}

// Spherical interpolation between two unit vectors.
Vec3d slerp(const Vec3d &u, const Vec3d &v, double t)
{
    const double w = std::acos(std::clamp(u.dot(v), -1., 1.));
    if (w < 1e-9)
        return u;
    return (std::sin((1. - t) * w) * u + std::sin(t * w) * v) / std::sin(w);
}

// A place along an edge where a cross section is put.
struct Station
{
    Vec3d p;
    // The piece of the edge the section is worked out for: its direction and its two faces.
    Vec3d dir;
    Vec3d n1;
    Vec3d n2;
    // Normal of the plane the section lies in. Where the edge bends that is the plane halfway
    // between the two pieces, so that the sweeps along both of them meet in it (a mitre joint).
    Vec3d plane;
    // The size of the cut here.
    double size{0.};
    // An outside edge, which is cut, or an inside one, which is filled.
    bool convex{true};
};

// The size of a cut at every place along the part of an edge that is cut, measured from where
// the cut starts.
struct SizeAlong
{
    double size{0.};
    double end_size{0.};
    // Of the part that is cut. 0 for a loop, which has the one size all around.
    double length{0.};
    // The lengths over which the cut grows at its start and shrinks at its end.
    double rise{0.};
    double fall{0.};
    Easing easing{Easing::Smooth};

    static double ease(Easing easing, double u)
    {
        u = std::clamp(u, 0., 1.);
        switch (easing) {
        case Easing::Linear: return u;
        case Easing::Smooth: return u * u * (3. - 2. * u);
        case Easing::Round: return std::sqrt(1. - (1. - u) * (1. - u));
        }
        return u;
    }
    double at(double s) const
    {
        if (length <= 0.)
            return size;
        const double base = size + (end_size - size) * std::clamp(s / length, 0., 1.);
        double share = 1.;
        if (rise > 0.)
            share *= ease(easing, s / rise);
        if (fall > 0.)
            share *= ease(easing, (length - s) / fall);
        return std::max(share * base, std::min(MIN_CUT_SIZE, base));
    }
};

// `offset` is how far from the start of the cut the edge given starts: it may be one stretch of it.
std::vector<Station> stations(const SharpEdge &edge, const SizeAlong &sizes, double offset)
{
    std::vector<Station> out;
    if (!edge.curved()) {
        const double length = (edge.b - edge.a).norm();
        if (length <= 0.)
            return out;
        const Vec3d dir = (edge.b - edge.a) / length;
        out.push_back({edge.a, dir, edge.n1, edge.n2, dir, sizes.at(offset), edge.convex});
        out.push_back({edge.b, dir, edge.n1, edge.n2, dir, sizes.at(offset + length), edge.convex});
        return out;
    }

    const int num_points = int(edge.path.size());
    const int num_pieces = edge.closed ? num_points : num_points - 1;
    if (int(edge.path_n1.size()) != num_pieces || int(edge.path_n2.size()) != num_pieces)
        return out;
    auto piece_dir = [&edge, num_points](int piece) {
        return Vec3d((edge.path[(piece + 1) % num_points] - edge.path[piece]).normalized());
    };
    for (int i = 0; i < num_points; ++i) {
        // The pieces before and after this vertex, the same one twice at the end of an open edge.
        int prev = i - 1;
        int next = i;
        if (edge.closed)
            prev = (i + num_points - 1) % num_points;
        else {
            if (prev < 0)
                prev = next;
            if (next >= num_pieces)
                next = prev;
        }
        if (i > 0)
            offset += (edge.path[i] - edge.path[i - 1]).norm();
        Station st;
        st.convex = edge.convex;
        st.size   = sizes.at(offset);
        st.p     = edge.path[i];
        st.dir   = piece_dir(prev);
        st.plane = (piece_dir(prev) + piece_dir(next)).normalized();
        // The section is square to the piece, so are the normals it is built from.
        auto square = [&st](const Vec3d &n) { return Vec3d((n - n.dot(st.dir) * st.dir).normalized()); };
        st.n1 = square(edge.path_n1[prev]);
        st.n2 = square(edge.path_n2[prev]);
        out.emplace_back(st);
    }
    return out;
}

// Slides a point of the section square to the piece along the piece into the plane of the station.
Vec3d into_plane(const Station &st, const Vec3d &offset)
{
    const double d = st.dir.dot(st.plane);
    return std::abs(d) < 1e-6 ? offset : Vec3d(offset - st.dir * (offset.dot(st.plane) / d));
}

// How far along each of the two faces a chamfer of the distances d1 and d2 reaches once its two
// new edges are rounded with `radius`, on an edge whose faces' normals are `angle` apart.
// Sets `radius` to what there is room for.
std::pair<double, double> smoothed_chamfer_reach(double angle, double d1, double d2, double &radius)
{
    // In the plane of the section the two faces leave the edge at PI - angle to one another.
    const Vec2d  p1(d1, 0.);
    const Vec2d  p2(d2 * std::cos(PI - angle), d2 * std::sin(PI - angle));
    const double length = (p2 - p1).norm();
    if (radius <= 1e-9 || length <= 1e-9) {
        radius = 0.;
        return {d1, d2};
    }
    const Vec2d  w  = (p2 - p1) / length;
    const double k1 = 1. / std::tan(0.5 * std::acos(std::clamp(w.x(), -1., 1.)));
    const double k2 = 1. / std::tan(0.5 * std::acos(std::clamp(-w.dot(p2.normalized()), -1., 1.)));
    // The two arcs leave some of the flat between them.
    radius = std::min(radius, 0.95 * length / (k1 + k2));
    return {d1 + radius * k1, d2 + radius * k2};
}

// How far from the edge the cut reaches onto its faces at most.
double reach_from_edge(double angle, const EdgeShape &shape)
{
    const double size = shape.largest_size();
    if (shape.profile == Profile::Fillet)
        // A circle of radius r tangent to both faces touches them r * tan(angle / 2) away from the edge.
        return size * std::tan(0.5 * angle);
    if (shape.profile == Profile::Cove)
        return size;
    double radius = shape.size > 0. ? shape.smoothing * size / shape.size : 0.;
    const std::pair<double, double> reach = smoothed_chamfer_reach(angle, size, shape.largest_size2(), radius);
    return std::max(reach.first, reach.second);
}

// The new cross section at a station, relative to it and square to its piece. Empty if there is none.
// Every section of a shape has the same number of points, they are joined one to one along the edge.
std::vector<Vec3d> section_at(const Station &st, const EdgeShape &shape, int segments)
{
    std::vector<Vec3d> section;
    const double angle = std::acos(std::clamp(st.n1.dot(st.n2), -1., 1.));
    if (angle <= 1e-3 || angle >= PI - 1e-3 || st.size <= 0.)
        return section;
    const double size = st.size;
    // Where the cut is smaller than asked for, all of its section is.
    const double ratio = shape.size > 0. ? size / shape.size : 1.;

    // Directions lying in each face, square to the edge, pointing away from it into the face.
    // At an outside edge a face falls away behind the other one, at an inside edge it rises in front of it.
    Vec3d t1 = st.n1.cross(st.dir).normalized();
    if ((t1.dot(st.n2) > 0.) == st.convex)
        t1 = -t1;
    Vec3d t2 = st.n2.cross(st.dir).normalized();
    if ((t2.dot(st.n1) > 0.) == st.convex)
        t2 = -t2;

    if (shape.profile == Profile::Fillet) {
        // A circle of radius r tangent to both faces touches them r * tan(angle / 2) away from the edge.
        // Its centre is inside the body at an outside edge, and out in the open at an inside one.
        const double side   = st.convex ? 1. : -1.;
        const Vec3d  center = size * std::tan(0.5 * angle) * t1 - side * size * st.n1;
        const int    steps  = std::max(segments, 2);
        auto normal = [&st, side](double t) { return Vec3d(side * slerp(st.n1, st.n2, t)); };
        if (shape.max_overhang_deg <= 0. || !st.convex) {
            for (int i = 0; i <= steps; ++i)
                section.emplace_back(center + size * normal(double(i) / double(steps)));
            return section;
        }

        // The arc is kept as far as it does not hang over more than allowed. From there the
        // section carries on straight, at that overhang, to the face the arc was heading for.
        const double limit   = std::sin(Geometry::deg2rad(std::clamp(shape.max_overhang_deg, 1., 89.)));
        auto         allowed = [&](double t) { return -normal(t).dot(shape.up) <= limit + 1e-9; };
        // The end of the arc that hangs over too much, if exactly one does.
        const bool cap_start = !allowed(0.) && allowed(1.);
        const bool cap_end   = allowed(0.) && !allowed(1.);
        double from = 0., to = 1.;
        if (cap_start || cap_end) {
            double bad = cap_start ? 0. : 1., good = 1. - bad;
            for (int i = 0; i < 40; ++i) {
                const double mid = 0.5 * (bad + good);
                (allowed(mid) ? good : bad) = mid;
            }
            (cap_start ? from : to) = good;
        }
        // Where the tangent of the arc at `t` meets the face with the normal `n`.
        auto on_face = [&](double t, const Vec3d &n, Vec3d &out) {
            const Vec3d  touch = center + size * normal(t);
            const Vec3d  along = normal(t).cross(st.dir);
            const double d     = along.dot(n);
            if (std::abs(d) < 1e-9)
                return false;
            out = touch - (touch.dot(n) / d) * along;
            return true;
        };
        Vec3d foot = Vec3d::Zero();
        const bool capped = (cap_start && on_face(from, st.n1, foot)) || (cap_end && on_face(to, st.n2, foot));
        if (!capped) {
            from = 0.;
            to   = 1.;
        }
        // One point more on the arc where there is no straight part, for the same number in all.
        const int on_arc = capped ? steps + 1 : steps + 2;
        if (capped && cap_start)
            section.emplace_back(foot);
        for (int i = 0; i < on_arc; ++i)
            section.emplace_back(center + size * normal(from + (to - from) * double(i) / double(on_arc - 1)));
        if (capped && cap_end)
            section.emplace_back(foot);
        return section;
    }

    if (shape.profile == Profile::Cove) {
        // An arc around the edge itself, from one face to the other: a scoop out of an outside
        // edge, a quarter round bead in an inside one.
        const int steps = std::max(segments, 2);
        for (int i = 0; i <= steps; ++i)
            section.emplace_back(size * slerp(t1, t2, double(i) / double(steps)));
        return section;
    }

    const double d1     = size;
    const double d2     = shape.size2 > 0. ? shape.size2 * ratio : size;
    double       radius = shape.smoothing * ratio;
    smoothed_chamfer_reach(angle, d1, d2, radius);
    const Vec3d p1 = d1 * t1;
    const Vec3d p2 = d2 * t2;
    if (shape.smoothing <= 0.) {
        section.emplace_back(p1);
        section.emplace_back(p2);
        return section;
    }
    // The corner at `corner` between the directions u and v, both leaving it, rounded: from u to v.
    const int steps = std::max(segments / 4, 2);
    auto round_off = [&section, radius, steps](const Vec3d &corner, const Vec3d &u, const Vec3d &v) {
        const double half   = 0.5 * std::acos(std::clamp(u.dot(v), -1., 1.));
        const double length = radius / std::tan(half);
        const Vec3d  center = corner + (radius / std::sin(half)) * (u + v).normalized();
        const Vec3d  from   = (corner + length * u - center).normalized();
        const Vec3d  to     = (corner + length * v - center).normalized();
        for (int i = 0; i <= steps; ++i)
            section.emplace_back(center + radius * slerp(from, to, double(i) / double(steps)));
    };
    const Vec3d w = (p2 - p1).normalized();
    if (radius <= 1e-9) {
        // No room to round anything: the plain chamfer, with as many points.
        for (int i = 0; i <= 2 * steps + 1; ++i)
            section.emplace_back(p1 + (p2 - p1) * double(i) / double(2 * steps + 1));
        return section;
    }
    round_off(p1, t1, w);
    round_off(p2, Vec3d(-w), t2);
    return section;
}

// The body to subtract where three filleted edges meet in the point `corner`, between the faces
// with the given outward normals: what is left there of the corner once the three edges are
// rounded sticks out of the ball of the given radius that touches all three faces.
// It is the piece of that ball's surface between the three touching points, joined to a point
// just outside the corner.
indexed_triangle_set make_blend_cutter(const Vec3d &corner, const std::array<Vec3d, 3> &normals, double radius, int segments)
{
    indexed_triangle_set cutter;
    Matrix3d m;
    m.row(0) = normals[0];
    m.row(1) = normals[1];
    m.row(2) = normals[2];
    if (std::abs(m.determinant()) < 1e-3)
        return cutter;
    // The centre of the ball is `radius` behind each of the three faces.
    const Vec3d center = corner + m.inverse() * Vec3d(-radius, -radius, -radius);

    const int steps = std::max(segments, 2);
    std::vector<std::vector<int>> index(steps + 1);
    // Row k holds the points with k steps towards the third normal.
    for (int k = 0; k <= steps; ++k) {
        const int row = steps - k;
        index[k].resize(row + 1);
        for (int j = 0; j <= row; ++j) {
            // The outline of the patch has to follow the arcs the filleted edges end with.
            const Vec3d base = row == 0 ? normals[2] : slerp(normals[0], normals[1], double(j) / double(row));
            const Vec3d dir  = slerp(base, normals[2], double(k) / double(steps));
            index[k][j] = int(cutter.vertices.size());
            cutter.vertices.emplace_back((center + radius * dir).cast<float>());
        }
    }
    for (int k = 0; k < steps; ++k)
        for (int j = 0; j < steps - k; ++j) {
            cutter.indices.emplace_back(index[k][j], index[k][j + 1], index[k + 1][j]);
            if (j + 1 < steps - k)
                cutter.indices.emplace_back(index[k][j + 1], index[k + 1][j + 1], index[k + 1][j]);
        }

    // Around the outline of the patch, in the direction opposite to that of its triangles.
    std::vector<int> outline;
    for (int j = 0; j <= steps; ++j)
        outline.push_back(index[0][j]);
    for (int k = 1; k <= steps; ++k)
        outline.push_back(index[k][steps - k]);
    for (int k = steps - 1; k >= 1; --k)
        outline.push_back(index[k][0]);

    const int apex = int(cutter.vertices.size());
    cutter.vertices.emplace_back((corner + 2. * OUTSIDE_MARGIN * (normals[0] + normals[1] + normals[2]).normalized()).cast<float>());
    for (size_t i = 0; i < outline.size(); ++i)
        cutter.indices.emplace_back(outline[(i + 1) % outline.size()], outline[i], apex);

    if (its_volume(cutter) < 0.f)
        its_flip_triangles(cutter);
    return cutter;
}

} // namespace

std::vector<SharpEdge> find_sharp_edges(const indexed_triangle_set &mesh, double min_angle_deg, double min_length)
{
    // A flat triangle has no normal, an edge next to one would go unnoticed.
    indexed_triangle_set its = mesh;
    resolve_flat_triangles(its);
    const std::vector<Segment> segments = sharp_segments(its, Geometry::deg2rad(min_angle_deg));

    const std::vector<Vec3i32> neighbors = its_face_neighbors(its);
    FaceReachScratch           reach_scratch;

    std::vector<std::vector<int>> at_vertex(its.vertices.size());
    for (int i = 0; i < int(segments.size()); ++i) {
        at_vertex[segments[i].va].push_back(i);
        at_vertex[segments[i].vb].push_back(i);
    }

    auto point = [&its](int v) { return its.vertices[v].cast<double>(); };
    auto other_end = [&segments](int seg, int v) { return segments[seg].va == v ? segments[seg].vb : segments[seg].va; };

    // Mesh edges that follow one another without a sharp turn are one edge as far as the user
    // is concerned: the side of a box, the rim of a cylinder, the outline of a rounded plate.
    const double cos_straight = std::cos(Geometry::deg2rad(0.5));

    // One piece of an edge being put together, its faces in the same order as on the first piece.
    struct Piece
    {
        int   vertex; // where the piece ends
        Vec3d n1;
        Vec3d n2;
        int   f1;
        int   f2;
    };

    std::vector<char> used(segments.size(), 0);
    std::vector<SharpEdge> out;
    for (int seed = 0; seed < int(segments.size()); ++seed) {
        if (used[seed])
            continue;
        used[seed] = 1;
        const Segment &s = segments[seed];

        bool closed = false;
        // Follows the edge from vertex `v`, reached along `heading`, as long as exactly one sharp mesh
        // edge carries on from there. Stops on coming back to `stop_at`, which closes the loop.
        auto walk = [&](int v, Vec3d heading, Vec3d n1, Vec3d n2, int stop_at) {
            std::vector<Piece> pieces;
            for (;;) {
                int next = -1;
                int continuations = 0;
                for (int cand : at_vertex[v]) {
                    const Vec3d cand_dir = (point(other_end(cand, v)) - point(v)).normalized();
                    if (cand_dir.dot(heading) > COS_MAX_TURN && segments[cand].convex == s.convex) {
                        ++continuations;
                        next = cand;
                    }
                }
                if (continuations != 1 || used[next])
                    break;
                used[next] = 1;
                const Segment &seg = segments[next];
                const int      to  = other_end(next, v);
                Piece piece{to, seg.n1, seg.n2, seg.f1, seg.f2};
                // Keep calling the same face the first one all along the edge.
                if (seg.n1.dot(n1) + seg.n2.dot(n2) < seg.n2.dot(n1) + seg.n1.dot(n2)) {
                    std::swap(piece.n1, piece.n2);
                    std::swap(piece.f1, piece.f2);
                }
                heading = (point(to) - point(v)).normalized();
                n1      = piece.n1;
                n2      = piece.n2;
                v       = to;
                pieces.emplace_back(piece);
                if (to == stop_at) {
                    closed = true;
                    break;
                }
            }
            return pieces;
        };

        const Vec3d dir = (point(s.vb) - point(s.va)).normalized();
        const std::vector<Piece> forward = walk(s.vb, dir, s.n1, s.n2, s.va);
        std::vector<Piece> backward;
        if (!closed)
            backward = walk(s.va, -dir, s.n1, s.n2, -1);

        // The vertices in order, and for every piece between them its faces.
        std::vector<int>   vertices;
        std::vector<Piece> pieces;
        for (auto it = backward.rbegin(); it != backward.rend(); ++it)
            vertices.push_back(it->vertex);
        vertices.push_back(s.va);
        // A piece walked backwards ends in the vertex it starts from when read forwards.
        for (auto it = backward.rbegin(); it != backward.rend(); ++it)
            pieces.push_back(*it);
        pieces.push_back({s.vb, s.n1, s.n2, s.f1, s.f2});
        vertices.push_back(s.vb);
        for (const Piece &piece : forward) {
            pieces.push_back(piece);
            if (piece.vertex != s.va)
                vertices.push_back(piece.vertex);
        }

        // An edge that comes back to where it started with a corner in between, like the outline
        // of a plate with one sharp corner, is a loop as well.
        if (!closed && vertices.size() > 3 && vertices.front() == vertices.back()) {
            closed = true;
            vertices.pop_back();
        }

        // Earlier cuts leave vertices a hair apart along the edges they made. A piece that short
        // has no dependable direction, so it is folded into its neighbour.
        {
            const double min_piece = 1e-3;
            std::vector<int> all = vertices;
            if (closed)
                all.push_back(vertices.front());
            std::vector<int>   kept_vertices{all.front()};
            std::vector<Piece> kept_pieces;
            for (size_t i = 0; i + 1 < all.size(); ++i) {
                const int  to   = all[i + 1];
                const bool last = i + 2 == all.size();
                if ((point(to) - point(kept_vertices.back())).norm() >= min_piece) {
                    kept_pieces.push_back(pieces[i]);
                    kept_vertices.push_back(to);
                } else if (last && !kept_pieces.empty())
                    // The edge has to end where it ends: stretch the piece before to reach.
                    kept_vertices.back() = to;
            }
            if (kept_pieces.empty())
                continue;
            if (closed)
                kept_vertices.pop_back();
            vertices = std::move(kept_vertices);
            pieces   = std::move(kept_pieces);
            if (closed && vertices.size() < 3)
                continue;
        }

        SharpEdge e;
        e.a      = point(vertices.front());
        e.b      = point(vertices.back());
        e.convex = s.convex;
        e.closed = closed;
        e.n1     = pieces.front().n1;
        e.n2     = pieces.front().n2;
        e.angle  = std::acos(std::clamp(e.n1.dot(e.n2), -1., 1.));

        bool straight = !closed;
        if (straight) {
            const Vec3d along = (e.b - e.a).normalized();
            for (size_t i = 0; i < pieces.size() && straight; ++i)
                straight = (point(vertices[i + 1]) - point(vertices[i])).normalized().dot(along) > cos_straight &&
                           same_direction(pieces[i].n1, e.n1) && same_direction(pieces[i].n2, e.n2);
        }
        if (!straight) {
            for (int v : vertices)
                e.path.emplace_back(point(v));
            for (const Piece &piece : pieces) {
                e.path_n1.emplace_back(piece.n1);
                e.path_n2.emplace_back(piece.n2);
            }
        }
        if (e.length() < min_length)
            continue;

        // Room on the two faces, measured square to the edge. A few places along it will do.
        e.max_setback = std::numeric_limits<double>::max();
        const size_t step = std::max<size_t>(1, pieces.size() / 8);
        for (size_t i = 0; i < pieces.size(); i += step) {
            const Vec3d from  = point(vertices[i]);
            const Vec3d along = (point(vertices[(i + 1) % vertices.size()]) - from).normalized();
            Vec3d t1 = pieces[i].n1.cross(along).normalized();
            if ((t1.dot(pieces[i].n2) > 0.) == s.convex)
                t1 = -t1;
            Vec3d t2 = pieces[i].n2.cross(along).normalized();
            if ((t2.dot(pieces[i].n1) > 0.) == s.convex)
                t2 = -t2;
            e.max_setback = std::min({e.max_setback, face_reach(its, neighbors, pieces[i].f1, pieces[i].n1, from, t1, reach_scratch),
                                      face_reach(its, neighbors, pieces[i].f2, pieces[i].n2, from, t2, reach_scratch)});
        }
        out.emplace_back(e);
    }

    std::sort(out.begin(), out.end(), [](const SharpEdge &l, const SharpEdge &r) { return l.length() > r.length(); });
    return out;
}

double setback(const SharpEdge &edge, const EdgeShape &shape) { return reach_from_edge(edge.angle, shape); }

namespace {

// A stretch of an edge that is cut in one sweep, and how much further than its two ends the
// cutter has to run to get through a bend that was left out.
struct Run
{
    SharpEdge edge;
    double    extend_front{0.};
    double    extend_back{0.};
    // How far along the edge the stretch starts.
    double    offset{0.};
};

// The part of an edge that is cut, with a vertex wherever the size of the cut has to be told:
// all along the stretches over which it grows and shrinks. And the size all along it.
struct Limited
{
    SharpEdge edge;
    SizeAlong sizes;
    bool      valid{false};
};

Limited limited(const SharpEdge &edge, const EdgeShape &shape, int segments)
{
    Limited out;
    out.sizes.size     = shape.size;
    out.sizes.end_size = shape.size;
    out.sizes.easing   = shape.easing;
    if (edge.curved() && edge.closed) {
        out.edge  = edge;
        out.valid = true;
        return out;
    }

    const std::vector<Vec3d> points = edge.polyline();
    std::vector<double>      at(points.size(), 0.);
    for (size_t i = 1; i < points.size(); ++i)
        at[i] = at[i - 1] + (points[i] - points[i - 1]).norm();
    // The cutter runs on past its ends by the margin. Where the cut ends within the edge it is
    // made that much shorter, so that it ends where asked.
    const double from = shape.inset_start > 0. ? shape.inset_start + END_MARGIN : 0.;
    const double to   = at.back() - (shape.inset_end > 0. ? shape.inset_end + END_MARGIN : 0.);
    const double min_piece = 1e-3;
    if (to - from < min_piece)
        return out;

    SizeAlong &sizes = out.sizes;
    sizes.length   = to - from;
    sizes.end_size = shape.end_size > 0. ? shape.end_size : shape.size;
    sizes.rise     = shape.transition_start < min_piece ? 0. : shape.transition_start;
    sizes.fall     = shape.transition_end < min_piece ? 0. : shape.transition_end;
    if (sizes.rise + sizes.fall > sizes.length) {
        const double fit = sizes.length / (sizes.rise + sizes.fall);
        sizes.rise *= fit;
        sizes.fall *= fit;
    }

    // Where the new edge gets vertices: at those of the old one, and where the size is told.
    struct Mark
    {
        double s;
        bool   fixed; // not to be moved: a vertex of the edge, or an end of the cut
    };
    std::vector<Mark> marks{{from, true}, {to, true}};
    for (size_t i = 0; i < at.size(); ++i)
        if (at[i] > from && at[i] < to)
            marks.push_back({at[i], true});
    const int steps = std::max(segments, 2);
    for (int k = 1; k <= steps; ++k) {
        // A round end is steep where it starts, the marks are closer together there.
        const double u = shape.easing == Easing::Round ? 1. - std::cos(0.5 * PI * double(k) / double(steps)) : double(k) / double(steps);
        if (sizes.rise > 0.)
            marks.push_back({from + sizes.rise * u, false});
        if (sizes.fall > 0.)
            marks.push_back({to - sizes.fall * u, false});
    }
    std::sort(marks.begin(), marks.end(), [](const Mark &l, const Mark &r) { return l.s < r.s; });
    std::vector<Mark> kept;
    for (const Mark &mark : marks) {
        if (kept.empty() || mark.s - kept.back().s >= min_piece)
            kept.push_back(mark);
        else if (mark.fixed && !kept.back().fixed)
            kept.back() = mark;
    }

    const bool curved = edge.curved();
    auto piece_of = [&at](double s) {
        size_t piece = 0;
        while (piece + 2 < at.size() && at[piece + 1] <= s)
            ++piece;
        return piece;
    };
    SharpEdge &cut = out.edge;
    cut.convex      = edge.convex;
    cut.max_setback = edge.max_setback;
    for (size_t i = 0; i < kept.size(); ++i) {
        const size_t piece = piece_of(kept[i].s);
        const double share = (kept[i].s - at[piece]) / std::max(at[piece + 1] - at[piece], 1e-12);
        cut.path.emplace_back(points[piece] + std::clamp(share, 0., 1.) * (points[piece + 1] - points[piece]));
        if (i + 1 < kept.size()) {
            const size_t middle = piece_of(0.5 * (kept[i].s + kept[i + 1].s));
            cut.path_n1.emplace_back(curved ? edge.path_n1[middle] : edge.n1);
            cut.path_n2.emplace_back(curved ? edge.path_n2[middle] : edge.n2);
        }
    }
    cut.a     = cut.path.front();
    cut.b     = cut.path.back();
    cut.n1    = cut.path_n1.front();
    cut.n2    = cut.path_n2.front();
    cut.angle = std::acos(std::clamp(cut.n1.dot(cut.n2), -1., 1.));
    if (cut.path.size() == 2) {
        // A straight stretch is described by its ends alone.
        cut.path.clear();
        cut.path_n1.clear();
        cut.path_n2.clear();
    }
    out.valid = true;
    return out;
}

std::vector<Run> split_runs(const SharpEdge &edge, const EdgeShape &shape)
{
    if (!edge.curved())
        return {{edge, 0., 0.}};

    const int num_points = int(edge.path.size());
    const int num_pieces = edge.closed ? num_points : num_points - 1;
    if (int(edge.path_n1.size()) != num_pieces || int(edge.path_n2.size()) != num_pieces)
        return {};
    auto point     = [&edge, num_points](int i) -> const Vec3d & { return edge.path[((i % num_points) + num_points) % num_points]; };
    auto piece_vec = [&point](int piece) { return Vec3d(point(piece + 1) - point(piece)); };

    // Vertices where the edge turns more tightly than the cut is wide, on the side it turns to.
    std::vector<char>   tight(num_points, 0);
    // What the tightness was judged by: how far the cut reaches towards the centre of the bend
    // at the vertex, and the sine of half the angle the edge turns by there.
    std::vector<double> need_at(num_points, 0.);
    std::vector<double> half_turn_sin(num_points, 1.);
    bool any_tight = false;
    for (int i = 0; i < num_points; ++i) {
        if (!edge.closed && (i == 0 || i == num_points - 1))
            continue;
        const int   prev = (i + num_pieces - 1) % num_pieces;
        const int   next = i % num_pieces;
        const Vec3d in   = piece_vec(prev);
        const Vec3d out  = piece_vec(next);
        const Vec3d din  = in.normalized();
        const Vec3d dout = out.normalized();
        const double turn = std::acos(std::clamp(din.dot(dout), -1., 1.));
        if (turn < Geometry::deg2rad(0.5))
            continue;
        const double radius = std::min(in.norm(), out.norm()) / (2. * std::sin(0.5 * turn));
        // Towards the centre of the bend.
        const Vec3d  inward = (dout - din).normalized();
        const Vec3d &n1     = edge.path_n1[next];
        const Vec3d &n2     = edge.path_n2[next];
        const double angle  = std::acos(std::clamp(n1.dot(n2), -1., 1.));
        const double reach  = reach_from_edge(angle, shape);
        Vec3d t1 = n1.cross(dout).normalized();
        if ((t1.dot(n2) > 0.) == edge.convex)
            t1 = -t1;
        Vec3d t2 = n2.cross(dout).normalized();
        if ((t2.dot(n1) > 0.) == edge.convex)
            t2 = -t2;
        // How far the cut reaches towards the centre of the bend. Exactly as far as the centre
        // is fine, the section then turns on the spot.
        const double need = std::max({reach * t1.dot(inward), reach * t2.dot(inward), OUTSIDE_MARGIN});
        need_at[i]       = need;
        half_turn_sin[i] = std::sin(0.5 * turn);
        if (radius < 0.98 * need) {
            tight[i]  = 1;
            any_tight = true;
        }
    }
    if (!any_tight)
        return {{edge, 0., 0.}};

    // Walk the edge as a sequence of vertex positions, a loop opened up right after a tight vertex.
    std::vector<int> order;
    if (edge.closed) {
        int start = 0;
        while (!tight[start])
            ++start;
        for (int k = 0; k <= num_points; ++k)
            order.push_back((start + k) % num_points);
    } else
        for (int i = 0; i < num_points; ++i)
            order.push_back(i);
    auto is_tight = [&](int pos) { return tight[order[pos]] != 0; };

    std::vector<Run> runs;
    const int count = int(order.size());
    // The vertex at a position before or after the walk: on a loop the walk carries on around,
    // so the bend it was opened in is seen from both sides. An open edge has nothing there (-1).
    auto vertex_at = [&](int pos) {
        if (edge.closed)
            return order[((pos % num_points) + num_points) % num_points];
        return pos >= 0 && pos < count ? order[pos] : -1;
    };
    // A piece between two tight vertices is inside a bend the cut cannot follow and is left out,
    // if it is short enough to be part of the bend: a long straight piece that runs from one
    // bend to the next has tight vertices at both ends too, and is what is to be cut.
    // The pieces that remain form stretches, which end wherever a tight vertex is reached.
    auto dropped = [&](int piece) {
        const int va = vertex_at(piece);
        const int vb = vertex_at(piece + 1);
        if (va < 0 || vb < 0 || !tight[va] || !tight[vb])
            return false;
        const double length = (edge.path[vb] - edge.path[va]).norm();
        auto part_of_bend = [&](int v) { return length / (2. * half_turn_sin[v]) < 0.98 * need_at[v]; };
        return part_of_bend(va) && part_of_bend(vb);
    };
    auto kept = [&](int piece) { return !dropped(piece); };
    for (int from = 0; from + 1 < count;) {
        if (!kept(from)) {
            ++from;
            continue;
        }
        int to = from + 1; // position of the last vertex of the stretch
        while (to + 1 < count && !is_tight(to) && kept(to))
            ++to;

        Run run;
        if (!edge.closed)
            for (int pos = 0; pos < from; ++pos)
                run.offset += (edge.path[order[pos + 1]] - edge.path[order[pos]]).norm();
        SharpEdge &sub = run.edge;
        sub.convex      = edge.convex;
        sub.closed      = false;
        sub.max_setback = edge.max_setback;
        for (int pos = from; pos <= to; ++pos)
            sub.path.push_back(edge.path[order[pos]]);
        for (int pos = from; pos < to; ++pos) {
            sub.path_n1.push_back(edge.path_n1[order[pos] % num_pieces]);
            sub.path_n2.push_back(edge.path_n2[order[pos] % num_pieces]);
        }
        sub.a     = sub.path.front();
        sub.b     = sub.path.back();
        sub.n1    = sub.path_n1.front();
        sub.n2    = sub.path_n2.front();
        sub.angle = std::acos(std::clamp(sub.n1.dot(sub.n2), -1., 1.));

        // Carry on through a bend that was left out: as far as the bend reaches in the direction
        // the stretch is heading where it meets it.
        const Vec3d dir_back  = (sub.path.back() - sub.path[sub.path.size() - 2]).normalized();
        const Vec3d dir_front = (sub.path.front() - sub.path[1]).normalized();
        for (int pos = to; pos < to + count && dropped(pos); ++pos)
            run.extend_back = std::max(run.extend_back, (edge.path[vertex_at(pos + 1)] - sub.path.back()).dot(dir_back));
        for (int pos = from - 1; pos > from - count && dropped(pos); --pos)
            run.extend_front = std::max(run.extend_front, (edge.path[vertex_at(pos)] - sub.path.front()).dot(dir_front));

        if (sub.path.size() == 2) {
            // A straight stretch is described by its ends alone.
            sub.path.clear();
            sub.path_n1.clear();
            sub.path_n2.clear();
        }
        runs.emplace_back(std::move(run));
        from = to;
    }
    return runs;
}

indexed_triangle_set build_cutter(const Run &run, const EdgeShape &shape, const SizeAlong &sizes, int segments);

} // namespace

std::vector<SectionStrip> profile_strips(const SharpEdge &edge, const EdgeShape &shape, int segments)
{
    std::vector<SectionStrip> out;
    if (shape.size <= 0.)
        return out;
    const Limited cut = limited(edge, shape, segments);
    if (!cut.valid)
        return out;
    for (const Run &run : split_runs(cut.edge, shape)) {
        SectionStrip strip;
        strip.closed = run.edge.curved() && run.edge.closed;
        for (const Station &st : stations(run.edge, cut.sizes, run.offset)) {
            std::vector<Vec3d> section = section_at(st, shape, segments);
            if (section.empty())
                return {};
            for (Vec3d &p : section)
                p = st.p + into_plane(st, p);
            strip.sections.emplace_back(std::move(section));
        }
        if (strip.sections.size() >= 2)
            out.emplace_back(std::move(strip));
    }
    return out;
}

std::vector<indexed_triangle_set> make_cutters(const SharpEdge &edge, const EdgeShape &shape, int segments)
{
    std::vector<indexed_triangle_set> out;
    if (shape.size <= 0.)
        return out;
    const Limited cut = limited(edge, shape, segments);
    if (!cut.valid)
        return out;
    for (const Run &run : split_runs(cut.edge, shape)) {
        indexed_triangle_set cutter = build_cutter(run, shape, cut.sizes, segments);
        if (cutter.indices.empty())
            return {};
        out.emplace_back(std::move(cutter));
    }
    return out;
}

indexed_triangle_set make_cutter(const SharpEdge &edge, const EdgeShape &shape, int segments)
{
    indexed_triangle_set all;
    for (const indexed_triangle_set &cutter : make_cutters(edge, shape, segments))
        its_merge(all, cutter);
    return all;
}

namespace {

indexed_triangle_set build_cutter(const Run &run, const EdgeShape &shape, const SizeAlong &sizes, int segments)
{
    indexed_triangle_set cutter;
    const SharpEdge &edge         = run.edge;
    const double     extend_front = run.extend_front;
    const double     extend_back  = run.extend_back;
    const double     size         = shape.largest_size();
    if (shape.size <= 0.)
        return cutter;
    std::vector<Station> sts = stations(edge, sizes, run.offset);
    if (sts.size() < 2)
        return cutter;
    // The body for an outside edge is what is cut away. It sticks out of the part by the margins,
    // sideways and at its ends. The one for an inside edge is what is put there: it reaches
    // into the part by the margin sideways, and stops that short of the ends of the edge,
    // where it would otherwise stick out of the faces the edge ends in.
    const double side = edge.convex ? 1. : -1.;
    const bool closed = edge.curved() && edge.closed;
    if (!closed) {
        // The cutter runs on a little past both ends. It keeps a section exactly at each end as
        // well: without one the face the edge ends in would cut every facet of the cutter across
        // its diagonal and leave a needle thin triangle each time.
        if (!edge.convex) {
            // Too short to stop short at both ends.
            if (edge.length() < 10. * END_MARGIN)
                return cutter;
            // Unless it carries on through a bend that was left out.
            if (extend_front <= 0.)
                sts.front().p += 2. * END_MARGIN * sts.front().dir;
            if (extend_back <= 0.)
                sts.back().p -= 2. * END_MARGIN * sts.back().dir;
        }
        Station before = sts.front();
        before.p -= (END_MARGIN + extend_front) * before.dir;
        before.plane = before.dir;
        Station after = sts.back();
        after.p += (END_MARGIN + extend_back) * after.dir;
        after.plane = after.dir;
        sts.insert(sts.begin(), before);
        sts.push_back(after);
    }

    // Cross section of the body at every station: the wedge between the edge and the new
    // profile, grown by the margin, outwards for a cutter and into the part for a filling.
    std::vector<std::vector<Vec3d>> rings;
    for (const Station &st : sts) {
        const std::vector<Vec3d> section = section_at(st, shape, segments);
        if (section.empty())
            return cutter;
        std::vector<Vec3d> ring;
        // Where the two faces, pushed out by the margin, meet.
        ring.emplace_back(side * OUTSIDE_MARGIN * (st.n1 + st.n2) / (1. + st.n1.dot(st.n2)));
        ring.emplace_back(section.front() + side * OUTSIDE_MARGIN * st.n1);
        ring.insert(ring.end(), section.begin(), section.end());
        ring.emplace_back(section.back() + side * OUTSIDE_MARGIN * st.n2);
        for (Vec3d &p : ring)
            p = st.p + into_plane(st, p);
        rings.emplace_back(std::move(ring));
    }
    const int num_rings = int(rings.size());
    const int n         = int(rings.front().size());

    // Going around a bend whose radius is the reach of the cut, the inner side of the section
    // stays put: all its positions around the bend are one point (and the new surface there a
    // piece of a sphere). Such runs of all but equal points are made one vertex, they would
    // otherwise be a fan of triangles too small to keep the right way round.
    const double weld = std::max(1e-4, 0.01 * size);
    std::vector<std::vector<int>> index(num_rings, std::vector<int>(n, -1));
    for (int i = 0; i < n; ++i) {
        Vec3d anchor = Vec3d::Zero();
        for (int r = 0; r < num_rings; ++r) {
            // The sections added past the two ends stay what they are, however short the way to them.
            const bool extra = !closed && (r <= 1 || r == num_rings - 1);
            if (r > 0 && !extra && (rings[r][i] - anchor).norm() < weld) {
                index[r][i] = index[r - 1][i];
                continue;
            }
            anchor      = rings[r][i];
            index[r][i] = int(cutter.vertices.size());
            cutter.vertices.emplace_back(anchor.cast<float>());
        }
        // A run that spans the place where a loop closes.
        if (closed && index[num_rings - 1][i] != index[0][i] && (rings[0][i] - anchor).norm() < weld) {
            const int merged = index[num_rings - 1][i];
            for (int r = num_rings - 1; r >= 0 && index[r][i] == merged; --r)
                index[r][i] = index[0][i];
        }
    }

    auto add_triangle = [&cutter](int a, int b, int c) {
        if (a != b && b != c && a != c)
            cutter.indices.emplace_back(a, b, c);
    };
    for (int r = 0; r < (closed ? num_rings : num_rings - 1); ++r) {
        const std::vector<int> &from = index[r];
        const std::vector<int> &to   = index[(r + 1) % num_rings];
        for (int i = 0; i < n; ++i) {
            const int j = (i + 1) % n;
            add_triangle(from[i], from[j], to[j]);
            add_triangle(from[i], to[j], to[i]);
        }
    }
    if (!closed) {
        // The whole section is visible from its first point, so the end caps are plain fans.
        for (int i = 1; i + 1 < n; ++i) {
            add_triangle(index.front()[0], index.front()[i + 1], index.front()[i]);
            add_triangle(index.back()[0], index.back()[i], index.back()[i + 1]);
        }
    }
    its_compactify_vertices(cutter);

    if (its_volume(cutter) < 0.f)
        its_flip_triangles(cutter);
    return cutter;
}

// Everything between the point `apex` and the ball, as a body: a round cone from the point that
// touches the ball all around, closed by the cap of the ball facing the point.
indexed_triangle_set tip_to_ball(const Vec3d &apex, const Vec3d &center, double radius, int segments)
{
    indexed_triangle_set cutter;
    const double distance = (apex - center).norm();
    if (radius < 1e-6 || distance <= radius)
        return cutter;
    const double cap    = std::acos(std::clamp(radius / distance, -1., 1.)); // half angle of the cap
    const Vec3d  pole   = (apex - center).normalized();
    const Vec3d  side   = pole.cross(std::abs(pole.x()) < 0.9 ? Vec3d::UnitX() : Vec3d::UnitY()).normalized();
    const Vec3d  up     = pole.cross(side);
    const int    around = std::max(4 * segments, 12);
    const int    rings  = std::max(segments, 3);

    cutter.vertices.emplace_back((center + radius * pole).cast<float>());
    for (int r = 1; r <= rings; ++r) {
        const double lat = cap * double(r) / double(rings);
        for (int a = 0; a < around; ++a) {
            const double lon = 2. * PI * double(a) / double(around);
            const Vec3d  dir = std::cos(lat) * pole + std::sin(lat) * (std::cos(lon) * side + std::sin(lon) * up);
            cutter.vertices.emplace_back((center + radius * dir).cast<float>());
        }
    }
    const int tip = int(cutter.vertices.size());
    cutter.vertices.emplace_back(apex.cast<float>());

    auto at = [around](int ring, int a) { return 1 + (ring - 1) * around + a % around; };
    for (int a = 0; a < around; ++a) {
        cutter.indices.emplace_back(0, at(1, a), at(1, a + 1));
        for (int r = 1; r < rings; ++r) {
            cutter.indices.emplace_back(at(r, a), at(r + 1, a), at(r + 1, a + 1));
            cutter.indices.emplace_back(at(r, a), at(r + 1, a + 1), at(r, a + 1));
        }
        cutter.indices.emplace_back(at(rings, a + 1), at(rings, a), tip);
    }
    return cutter;
}

} // namespace

std::vector<Corner> find_corners(const indexed_triangle_set &mesh, double min_angle_deg)
{
    indexed_triangle_set its = mesh;
    resolve_flat_triangles(its);
    const std::vector<Segment> segments = sharp_segments(its, Geometry::deg2rad(min_angle_deg));

    // The sharp mesh edges at every vertex.
    std::vector<std::vector<int>> at_vertex(its.vertices.size());
    for (int i = 0; i < int(segments.size()); ++i) {
        at_vertex[segments[i].va].push_back(i);
        at_vertex[segments[i].vb].push_back(i);
    }

    // Length of the edge that leaves vertex `v` along the sharp mesh edge `seg`, followed the way
    // find_sharp_edges() does. Measured on the mesh and not looked up in the edges found there:
    // those leave out the short ones, which are the ones that limit a cut the most.
    auto edge_length = [&](int v, int seg) {
        const int start  = v;
        double    length = 0.;
        for (size_t steps = 0; steps < segments.size(); ++steps) {
            const int   to = segments[seg].va == v ? segments[seg].vb : segments[seg].va;
            const Vec3d d  = its.vertices[to].cast<double>() - its.vertices[v].cast<double>();
            length += d.norm();
            if (to == start)
                break;
            int next          = -1;
            int continuations = 0;
            for (int cand : at_vertex[to]) {
                const int   end      = segments[cand].va == to ? segments[cand].vb : segments[cand].va;
                const Vec3d cand_dir = (its.vertices[end].cast<double>() - its.vertices[to].cast<double>()).normalized();
                if (cand_dir.dot(d.normalized()) > COS_MAX_TURN && segments[cand].convex == segments[seg].convex) {
                    ++continuations;
                    next = cand;
                }
            }
            if (continuations != 1)
                break;
            v   = to;
            seg = next;
        }
        return length;
    };

    std::vector<Corner> out;
    for (int v = 0; v < int(at_vertex.size()); ++v) {
        // Exactly three edges, all of them outside ones.
        if (at_vertex[v].size() != 3)
            continue;
        Corner corner;
        corner.p = its.vertices[v].cast<double>();
        bool ok = true;
        for (int k = 0; k < 3 && ok; ++k) {
            const Segment &seg = segments[at_vertex[v][k]];
            const int      to  = seg.va == v ? seg.vb : seg.va;
            const Vec3d    d   = its.vertices[to].cast<double>() - corner.p;
            ok = seg.convex && d.norm() > 1e-6;
            corner.dirs[k] = d.normalized();
        }
        // The three edges have to point three different ways.
        if (!ok || std::abs(corner.dirs[0].cross(corner.dirs[1]).dot(corner.dirs[2])) < 1e-3)
            continue;

        corner.max_reach = std::numeric_limits<double>::max();
        for (int seg : at_vertex[v])
            corner.max_reach = std::min(corner.max_reach, edge_length(v, seg));
        corner.axis = (corner.dirs[0] + corner.dirs[1] + corner.dirs[2]).normalized();
        out.emplace_back(corner);
    }

    // Pointed tips: vertices the surface falls away from on every side. The faces around one
    // all lean back from a common axis, and every mesh edge leaving it heads into the body.
    std::vector<char> is_corner(its.vertices.size(), 0);
    for (int v = 0; v < int(at_vertex.size()); ++v)
        if (at_vertex[v].size() == 3)
            is_corner[v] = 1;
    std::vector<Vec3d>              normal_sum(its.vertices.size(), Vec3d::Zero());
    std::vector<std::vector<int>>   faces_at(its.vertices.size());
    std::vector<Vec3d>              face_normal(its.indices.size(), Vec3d::Zero());
    for (int f = 0; f < int(its.indices.size()); ++f) {
        const stl_triangle_vertex_indices &face = its.indices[f];
        const Vec3d p0 = its.vertices[face[0]].cast<double>();
        const Vec3d n  = (its.vertices[face[1]].cast<double>() - p0).cross(its.vertices[face[2]].cast<double>() - p0);
        if (n.norm() < 1e-12)
            continue;
        face_normal[f] = n.normalized();
        for (int i = 0; i < 3; ++i) {
            normal_sum[face[i]] += face_normal[f];
            faces_at[face[i]].push_back(f);
        }
    }
    // Flatter than this is a bump, not a point: every line down the side has to stay within
    // 75 degrees of the axis.
    const double min_cos_opening = std::cos(Geometry::deg2rad(75.));
    for (int v = 0; v < int(its.vertices.size()); ++v) {
        if (is_corner[v] || faces_at[v].size() < 3 || normal_sum[v].norm() < 1e-6)
            continue;
        Corner tip;
        tip.pointed     = true;
        tip.p           = its.vertices[v].cast<double>();
        tip.cos_opening = 1.;
        tip.max_reach   = std::numeric_limits<double>::max();
        // The axis is the direction all the mesh edges leaving the point make the same angle
        // with, as nearly as can be: the least squares answer to e . w = 1 for every edge e.
        // (The sum of the face normals would do for an evenly meshed cone only.)
        {
            Matrix3d ata = Matrix3d::Zero();
            Vec3d    atb = Vec3d::Zero();
            for (int f : faces_at[v])
                for (int i = 0; i < 3; ++i)
                    if (const int other = its.indices[f][i]; other != v) {
                        const Vec3d d = its.vertices[other].cast<double>() - tip.p;
                        if (d.norm() < 1e-9)
                            continue;
                        const Vec3d e = d.normalized();
                        ata += e * e.transpose();
                        atb += e;
                    }
            if (std::abs(ata.determinant()) < 1e-9)
                continue; // the edges all lie in one plane, there is no point here
            const Vec3d w = ata.inverse() * atb;
            if (w.norm() < 1e-9 || w.dot(-normal_sum[v]) <= 0.)
                continue;
            tip.axis = w.normalized();
        }
        bool ok = true;
        for (int f : faces_at[v]) {
            // Every face leans back from the axis.
            if (face_normal[f].dot(tip.axis) > -0.05) {
                ok = false;
                break;
            }
            for (int i = 0; i < 3; ++i) {
                const int other = its.indices[f][i];
                if (other == v)
                    continue;
                const Vec3d  d   = its.vertices[other].cast<double>() - tip.p;
                const double len = d.norm();
                if (len < 1e-9)
                    continue;
                tip.cos_opening = std::min(tip.cos_opening, d.dot(tip.axis) / len);
                tip.max_reach   = std::min(tip.max_reach, len);
            }
        }
        if (!ok || tip.cos_opening < min_cos_opening || tip.max_reach == std::numeric_limits<double>::max())
            continue;
        // Around a point the faces look out in every direction. On an edge or a rim they look out
        // to two sides only, which leaves half of the way around the axis with no face at all.
        {
            const Vec3d side = tip.axis.cross(std::abs(tip.axis.x()) < 0.9 ? Vec3d::UnitX() : Vec3d::UnitY()).normalized();
            const Vec3d up   = tip.axis.cross(side);
            std::vector<double> headings;
            for (int f : faces_at[v]) {
                const Vec3d &n = face_normal[f];
                if (Vec3d(n - n.dot(tip.axis) * tip.axis).norm() > 0.05)
                    headings.push_back(std::atan2(n.dot(up), n.dot(side)));
            }
            if (headings.size() < 3)
                continue;
            std::sort(headings.begin(), headings.end());
            double gap = headings.front() + 2. * PI - headings.back();
            for (size_t i = 0; i + 1 < headings.size(); ++i)
                gap = std::max(gap, headings[i + 1] - headings[i]);
            if (gap > Geometry::deg2rad(170.))
                continue;
        }
        out.emplace_back(tip);
    }
    return out;
}

indexed_triangle_set make_corner_cutter(const Corner &corner, double size, Profile profile, int segments)
{
    indexed_triangle_set cutter;
    if (size <= 0.)
        return cutter;

    if (profile == Profile::Cove) {
        cutter = its_make_sphere(size, PI / double(std::max(2 * segments, 8)));
        for (stl_vertex &v : cutter.vertices)
            v += corner.p.cast<float>();
        return cutter;
    }

    if (corner.pointed) {
        const double cos_a = std::clamp(corner.cos_opening, 0.05, 0.9999);
        const double sin_a = std::sqrt(1. - cos_a * cos_a);
        const double margin = std::min(OUTSIDE_MARGIN, 0.05 * size);
        const Vec3d  apex   = corner.p - margin * corner.axis;
        if (profile == Profile::Chamfer) {
            // A flat cut square to the axis, `size` down the side. The cutter is a round slab
            // from there to past the point, wide enough for the whole tip.
            const double depth  = size * cos_a;
            const double radius = 1.2 * size * sin_a + OUTSIDE_MARGIN;
            const Vec3d  side   = corner.axis.cross(std::abs(corner.axis.x()) < 0.9 ? Vec3d::UnitX() : Vec3d::UnitY()).normalized();
            const Vec3d  up     = corner.axis.cross(side);
            const int    around = std::max(4 * segments, 12);
            const Vec3d  bottom = corner.p + depth * corner.axis;
            for (int a = 0; a < around; ++a) {
                const double lon = 2. * PI * double(a) / double(around);
                const Vec3d  out = radius * (std::cos(lon) * side + std::sin(lon) * up);
                cutter.vertices.emplace_back((bottom + out).cast<float>());
                cutter.vertices.emplace_back((apex + out).cast<float>());
            }
            const int bottom_center = int(cutter.vertices.size());
            cutter.vertices.emplace_back(bottom.cast<float>());
            const int top_center = int(cutter.vertices.size());
            cutter.vertices.emplace_back(apex.cast<float>());
            for (int a = 0; a < around; ++a) {
                const int b0 = 2 * a, t0 = 2 * a + 1, b1 = 2 * ((a + 1) % around), t1 = 2 * ((a + 1) % around) + 1;
                cutter.indices.emplace_back(b0, b1, t1);
                cutter.indices.emplace_back(b0, t1, t0);
                cutter.indices.emplace_back(bottom_center, b1, b0);
                cutter.indices.emplace_back(top_center, t0, t1);
            }
        } else {
            // The ball that sits in the round cone the tip fits in and touches it `size` down
            // the side: its centre is on the axis, and what goes is all there is beyond it.
            cutter = tip_to_ball(apex, corner.p + (size / cos_a) * corner.axis, size * sin_a / cos_a, segments);
        }
        if (!cutter.indices.empty() && its_volume(cutter) < 0.f)
            its_flip_triangles(cutter);
        return cutter;
    }

    Matrix3d m;
    m.row(0) = corner.dirs[0];
    m.row(1) = corner.dirs[1];
    m.row(2) = corner.dirs[2];
    if (std::abs(m.determinant()) < 1e-3)
        return cutter;

    // The point at the same distance `size` along all three edges, seen from the corner: for a
    // round the centre of the sphere, which makes the sphere touch every edge that far out.
    const Vec3d  to_center = m.inverse() * Vec3d(size, size, size);
    const Vec3d  axis      = to_center.normalized(); // into the body
    // A point just outside the body, the tip of the cutter.
    const double margin    = std::min(OUTSIDE_MARGIN, 0.05 * size);
    const Vec3d  apex      = corner.p - margin * axis;

    if (profile == Profile::Chamfer) {
        // A flat cut through the three points on the edges. The cutter is the pyramid from the
        // tip to that triangle, the triangle taken a little larger so that its corners are
        // clear of the body.
        std::array<Vec3d, 3> pts;
        Vec3d centroid = Vec3d::Zero();
        for (int k = 0; k < 3; ++k) {
            pts[k] = corner.p + size * corner.dirs[k];
            centroid += pts[k] / 3.;
        }
        for (const Vec3d &pt : pts)
            cutter.vertices.emplace_back((centroid + 1.1 * (pt - centroid)).cast<float>());
        cutter.vertices.emplace_back(apex.cast<float>());
        cutter.indices.emplace_back(0, 1, 2);
        cutter.indices.emplace_back(0, 3, 1);
        cutter.indices.emplace_back(1, 3, 2);
        cutter.indices.emplace_back(2, 3, 0);
    } else {
        // What goes is everything between the tip and the sphere. The three edges lie on a
        // slightly narrower cone than the one that touches it from the tip of the cutter, so
        // all of the corner is inside.
        const double radius = std::sqrt(std::max(to_center.squaredNorm() - size * size, 0.));
        cutter = tip_to_ball(apex, corner.p + to_center, radius, segments);
        if (cutter.indices.empty())
            return cutter;
    }

    if (its_volume(cutter) < 0.f)
        its_flip_triangles(cutter);
    return cutter;
}

bool check(const std::vector<EdgeCut> &edges, const std::vector<CornerCut> &corners, int segments, std::string *error,
           const std::function<bool()> &canceled)
{
    auto fail = [error](const std::string &msg) {
        if (error != nullptr)
            *error = msg;
        return false;
    };
    auto sound = [&canceled](const indexed_triangle_set &cutter) {
        throw_if_canceled(canceled);
        ExactMesh piece;
        return to_exact(cutter, piece) && !CGAL::Polygon_mesh_processing::does_self_intersect(piece);
    };
    try {
        for (const EdgeCut &cut : edges) {
            const std::vector<indexed_triangle_set> cutters = make_cutters(cut.edge, cut.shape, segments);
            if (cutters.empty())
                return fail(_u8L("A selected edge cannot be shaped at this size."));
            for (const indexed_triangle_set &cutter : cutters)
                if (!sound(cutter))
                    return fail(_u8L("The size is too large for a selected edge: the cut would fold over itself. Try a smaller size."));
        }
        for (const CornerCut &cut : corners) {
            if (cut.size > cut.corner.max_reach + 1e-6)
                return fail(_u8L("The size is larger than an edge at a selected corner is long."));
            const indexed_triangle_set cutter = make_corner_cutter(cut.corner, cut.size, cut.profile, segments);
            if (cutter.indices.empty() || !sound(cutter))
                return fail(_u8L("A selected corner cannot be cut at this size."));
        }
    } catch (const Canceled &) {
        return fail({});
    } catch (const std::exception &ex) {
        return fail(ex.what());
    }
    return true;
}

// apply(), throwing Canceled when the cut is called off.
static bool apply_or_cancel(indexed_triangle_set &its, const std::vector<EdgeCut> &edges, const std::vector<CornerCut> &corners, int segments,
                            std::string *error, const CancelFn &canceled)
{
    auto fail = [error](const std::string &msg) {
        if (error != nullptr)
            *error = msg;
        return false;
    };

    if (edges.empty() && corners.empty())
        return fail(_u8L("Nothing selected"));

    Trace trace("apply");
    indexed_triangle_set result = its;
    resolve_flat_triangles(result);
    trace.step("part cleaned", result.indices.size());

    // Everything that has to go is put together first and taken off the part in one cut.
    // The same for what is put into inside edges, which is joined to the part before that.
    struct Sum
    {
        ExactMesh mesh;
        bool      empty{true};
    };
    Sum removal, filling;
    // Throws on failure.
    auto add_to = [&trace, &canceled](Sum &sum, const indexed_triangle_set &cutter) {
        ExactMesh &removal       = sum.mesh;
        bool      &removal_empty = sum.empty;
        throw_if_canceled(canceled);
        ExactMesh piece;
        if (!to_exact(cutter, piece))
            throw Slic3r::RuntimeError(_u8L("The cut for a selected edge could not be built."));
        // Happens where the edge bends more tightly than the cut is wide: on the inside of
        // the bend the swept section runs into itself.
        if (CGAL::Polygon_mesh_processing::does_self_intersect(piece))
            throw Slic3r::RuntimeError(_u8L("The size is too large for a selected edge: the cut would fold over itself. Try a smaller size."));
        if (removal_empty) {
            removal       = std::move(piece);
            removal_empty = false;
        } else if (!exact_union(removal, piece, canceled))
            throw Slic3r::RuntimeError(_u8L("The cuts for the selected edges could not be combined."));
        trace.step("cutter added, faces of all so far", removal.number_of_faces());
    };
    auto add = [&add_to, &removal](const indexed_triangle_set &cutter) { add_to(removal, cutter); };
    try {
        for (const EdgeCut &cut : edges) {
            const std::vector<indexed_triangle_set> cutters = make_cutters(cut.edge, cut.shape, segments);
            if (cutters.empty())
                return fail(_u8L("A selected edge cannot be shaped at this size."));
            for (const indexed_triangle_set &cutter : cutters)
                add_to(cut.edge.convex ? removal : filling, cutter);
        }
        for (const CornerCut &cut : corners) {
            const indexed_triangle_set cutter = make_corner_cutter(cut.corner, cut.size, cut.profile, segments);
            if (cutter.indices.empty())
                return fail(_u8L("A selected corner cannot be cut at this size."));
            add(cutter);
        }
    } catch (const std::exception &ex) {
        return fail(ex.what());
    }

    {
        // Corners where three of the filleted edges meet. Filleting the edges leaves a three sided
        // point there, a corner cutter turns it into a piece of a sphere. Only where the three
        // are plain fillets that arrive with their full radius, and the same one.
        struct End
        {
            Vec3d  p;
            Vec3d  n1;
            Vec3d  n2;
            double radius;
        };
        std::vector<End> ends;
        for (const EdgeCut &cut : edges) {
            const SharpEdge &edge  = cut.edge;
            const EdgeShape &shape = cut.shape;
            if (!edge.convex || (edge.curved() && edge.closed) || shape.profile != Profile::Fillet || shape.max_overhang_deg > 0.)
                continue;
            const bool   curved = edge.curved();
            const double radius_back = shape.end_size > 0. ? shape.end_size : shape.size;
            if (shape.inset_start <= 0. && shape.transition_start <= 0.)
                ends.push_back({curved ? edge.path.front() : edge.a, curved ? edge.path_n1.front() : edge.n1, curved ? edge.path_n2.front() : edge.n2, shape.size});
            if (shape.inset_end <= 0. && shape.transition_end <= 0.)
                ends.push_back({curved ? edge.path.back() : edge.b, curved ? edge.path_n1.back() : edge.n1, curved ? edge.path_n2.back() : edge.n2, radius_back});
        }
        std::vector<char> done(ends.size(), 0);
        for (size_t i = 0; i < ends.size(); ++i) {
            if (done[i])
                continue;
            std::vector<Vec3d> normals;
            int  count = 0;
            bool alike = true;
            for (size_t j = i; j < ends.size(); ++j) {
                if (done[j] || (ends[j].p - ends[i].p).norm() > 1e-4)
                    continue;
                done[j] = 1;
                ++count;
                alike = alike && std::abs(ends[j].radius - ends[i].radius) < 1e-6;
                for (const Vec3d &n : {ends[j].n1, ends[j].n2})
                    if (std::none_of(normals.begin(), normals.end(), [&n](const Vec3d &known) { return same_direction(known, n); }))
                        normals.push_back(n);
            }
            if (count != 3 || normals.size() != 3 || !alike)
                continue;
            const indexed_triangle_set cutter = make_blend_cutter(ends[i].p, {normals[0], normals[1], normals[2]}, ends[i].radius, segments);
            if (cutter.indices.empty())
                continue;
            try {
                add(cutter);
            } catch (const std::exception &ex) {
                return fail(ex.what());
            }
        }
    }

    try {
        throw_if_canceled(canceled);
        ExactMesh body;
        if (!to_exact(result, body))
            return fail(_u8L("The part is not a closed, watertight body. Repair it first."));
        trace.step("part converted");
        if (!filling.empty && !exact_union(body, filling.mesh, canceled))
            return fail(_u8L("The inside edges of this part cannot be filled"));
        if (!removal.empty && !exact_difference(body, removal.mesh, canceled))
            return fail(_u8L("The cut cannot be made on this part"));
        trace.step("cut made");
        result = from_exact(body);
        trace.step("result converted", result.indices.size());
        // The exact result has points that are distinct by less than can be told apart once
        // stored as floating point numbers. Left alone they make triangles of no width that
        // lie folded over their neighbours, and the next cut made here would refuse the part.
        weld_vertices(result, 1e-5);
        trace.step("vertices welded");
        resolve_flat_triangles(result);
        trace.step("flat triangles resolved");
    } catch (const std::exception &ex) {
        // TRN %1% is the reason given by the geometry library, in English.
        return fail(Slic3r::format(_u8L("Mesh boolean failed: %1%"), ex.what()));
    }
    if (result.indices.empty())
        return fail(_u8L("Nothing left of the part, the size is too large"));

    its = std::move(result);
    return true;
}

bool apply(indexed_triangle_set &its, const std::vector<EdgeCut> &edges, const std::vector<CornerCut> &corners, int segments, std::string *error,
           const std::function<bool()> &canceled)
{
    try {
        return apply_or_cancel(its, edges, corners, segments, error, canceled);
    } catch (const Canceled &) {
        if (error != nullptr)
            error->clear();
        return false;
    }
}

namespace {

// A flat piece of the surface: facets next to one another with one normal.
struct Panel
{
    Vec3d            normal{Vec3d::Zero()};
    std::vector<int> facets;
};

// Where two panels meet.
struct Link
{
    int p{-1};
    int q{-1};
    // A facet of each next to the other.
    int facet_p{-1};
    int facet_q{-1};
    // The line the shared edges lie on, if they do, and how much of it they take.
    Vec3d  point{Vec3d::Zero()};
    Vec3d  dir{Vec3d::UnitX()};
    double from{0.};
    double to{0.};
    bool   straight{true};
    // Angle between the two normals, positive where the surface bends outward.
    double turn{0.};

    double length() const { return to - from; }
    int    other(int panel) const { return panel == p ? q : p; }
};

double distance_to_line(const Vec3d &x, const Vec3d &point, const Vec3d &dir) { return (x - point).cross(dir).norm(); }

// A panel that is a rung of a strip: two straight sides running alongside each other.
struct Rung
{
    int    side[2]{-1, -1}; // links
    double width{0.};
};

// An edge of the border of a strip, the way the strip has it, and the panel across.
struct Border
{
    int va, vb, panel;
};

// What a strip was found to be, for joining strips that follow one another around a bend.
struct Strip
{
    std::vector<int> rungs;
    int    pa{-1}, pb{-1};
    Vec3d  na, nb;
    // The line its two faces meet in.
    Vec3d  on_edge, dir;
    std::vector<Border> border;
    // The panels at its ends.
    std::vector<int> ends;
};

// Where three planes meet.
bool planes_meet(const Vec3d &n1, const Vec3d &p1, const Vec3d &n2, const Vec3d &p2, const Vec3d &n3, const Vec3d &p3, Vec3d &out)
{
    Matrix3d m;
    m.row(0) = n1;
    m.row(1) = n2;
    m.row(2) = n3;
    if (std::abs(m.determinant()) < 1e-6)
        return false;
    out = m.inverse() * Vec3d(n1.dot(p1), n2.dot(p2), n3.dot(p3));
    return true;
}

} // namespace

namespace {

// The flat pieces of a mesh and how they meet, and the strips of them that take the place of an edge.
struct BlendFinder
{
    const indexed_triangle_set &its;
    const double                min_angle;
    const int                   num_faces;
    std::vector<Vec3d>          normals;
    std::vector<Vec3i32>        neighbors;
    std::vector<int>            panel_of;
    std::vector<Panel>          panels;
    std::vector<Link>           links;
    std::vector<std::vector<int>> links_at;
    std::vector<Rung>           rungs;
    FaceReachScratch            reach_scratch;
    std::vector<char>           in_strip;

    BlendFinder(const indexed_triangle_set &mesh, double min_angle_deg);
    Vec3d point(int v) const { return its.vertices[v].cast<double>(); }
    bool  is_rung(int p) const { return rungs[p].side[0] >= 0; }
    int   next_rung(int p, int side) const;
    std::vector<Blend> find_all();
    // The blend made of the panels row[begin..end], which the links row_links[begin..end + 1]
    // run between, the first and the last of them to the two faces. One that was asked for by
    // naming the two faces is not held to what tells a strip found by itself from a plain face.
    bool make(const std::vector<int> &row, const std::vector<int> &row_links, size_t begin, size_t end, bool asked_for, Blend &blend,
              Strip *strip = nullptr);
    // Strips that follow one another all the way around, such as along the rim of a cylinder,
    // are one blend whose edge is a loop.
    void join_loops(std::vector<Blend> &blends, std::vector<Strip> &strips) const;
    // What makes an inside edge sharp again, see there.
    bool inside_patch(int pa, int pb, const int end_panels[2], const Vec3d corner[2], const std::vector<Border> &border, Blend &blend) const;
    // The facets that fill an outline in a plane. The outline is given as its edges, each from
    // one vertex to the next with the inside on the left when seen against `normal`. A vertex is
    // one of the mesh, or with -1 - i the i-th of `extra`. `fresh` are the edges of it that the
    // mesh does not have yet: they must not run across the others.
    bool fill_outline(const std::vector<std::pair<int, int>> &outline, const std::vector<std::pair<int, int>> &fresh, const Vec3d &normal,
                      const Vec3d *extra, std::vector<Vec3i32> &out, double &area) const;
};

BlendFinder::BlendFinder(const indexed_triangle_set &mesh, double min_angle_deg)
    : its(mesh), min_angle(Geometry::deg2rad(min_angle_deg)), num_faces(int(mesh.indices.size()))
{
    // Facets whose normals are closer than this are one flat piece.
    const double cos_flat = 1. - 1e-5;
    normals.assign(num_faces, Vec3d::Zero());
    for (int f = 0; f < num_faces; ++f) {
        const stl_triangle_vertex_indices &face = its.indices[f];
        const Vec3d  n   = (point(face[1]) - point(face[0])).cross(point(face[2]) - point(face[0]));
        const double len = n.norm();
        if (len > 1e-12)
            normals[f] = n / len;
    }
    neighbors = its_face_neighbors(its);

    // The panels.
    panel_of.assign(num_faces, -1);
    std::vector<int>   queue;
    for (int seed = 0; seed < num_faces; ++seed) {
        if (panel_of[seed] >= 0 || normals[seed].isZero())
            continue;
        const int id = int(panels.size());
        panels.emplace_back();
        panels.back().normal = normals[seed];
        queue.assign(1, seed);
        panel_of[seed] = id;
        while (!queue.empty()) {
            const int f = queue.back();
            queue.pop_back();
            panels[id].facets.push_back(f);
            for (int i = 0; i < 3; ++i) {
                const int n = neighbors[f][i];
                if (n >= 0 && panel_of[n] < 0 && !normals[n].isZero() && normals[n].dot(normals[seed]) > cos_flat) {
                    panel_of[n] = id;
                    queue.push_back(n);
                }
            }
        }
    }

    // Where they meet.
    std::unordered_map<uint64_t, int> link_of;
    links_at.resize(panels.size());
    for (int f = 0; f < num_faces; ++f) {
        const int p = panel_of[f];
        if (p < 0)
            continue;
        for (int i = 0; i < 3; ++i) {
            const int g = neighbors[f][i];
            if (g < 0 || g < f)
                continue;
            const int q = panel_of[g];
            if (q < 0 || q == p)
                continue;
            const int   va = its.indices[f][i];
            const int   vb = its.indices[f][(i + 1) % 3];
            const Vec3d a  = point(va);
            const Vec3d b  = point(vb);
            if ((b - a).norm() < 1e-9)
                continue;
            auto [it, is_new] = link_of.try_emplace(edge_key(p, q), int(links.size()));
            if (is_new) {
                Link link;
                link.p       = p;
                link.q       = q;
                link.facet_p = f;
                link.facet_q = g;
                link.point   = a;
                link.dir     = (b - a).normalized();
                link.to      = (b - a).norm();
                const double angle = std::acos(std::clamp(panels[p].normal.dot(panels[q].normal), -1., 1.));
                // The facet f runs a -> b counter clockwise seen from outside.
                link.turn = normals[f].cross(normals[g]).dot(b - a) > 0. ? angle : -angle;
                links.emplace_back(link);
                links_at[p].push_back(it->second);
                links_at[q].push_back(it->second);
            } else {
                Link &link = links[it->second];
                for (const Vec3d &x : {a, b}) {
                    if (distance_to_line(x, link.point, link.dir) > 1e-3)
                        link.straight = false;
                    const double at = (x - link.point).dot(link.dir);
                    link.from = std::min(link.from, at);
                    link.to   = std::max(link.to, at);
                }
            }
        }
    }

    // The rungs: panels with two sides alongside each other. The sides a strip has are bent
    // only a little, so those are tried first.
    rungs.resize(panels.size());
    auto find_sides = [&](int p, bool gentle_only) {
        // Each link in turn is taken for one side, the longest first: on a strip that goes
        // around a bend the ends of a rung can be longer than its sides.
        std::vector<int> tried;
        for (int l : links_at[p])
            if (links[l].straight && (!gentle_only || std::abs(links[l].turn) < min_angle))
                tried.push_back(l);
        std::sort(tried.begin(), tried.end(), [this](int l, int r) { return links[l].length() > links[r].length(); });
        for (int one : tried) {
            std::vector<int> alongside;
            for (int l : links_at[p])
                if (links[l].straight && std::abs(links[l].dir.dot(links[one].dir)) > 0.9999 && links[l].length() > 0.3 * links[one].length())
                    alongside.push_back(l);
            if (alongside.size() != 2)
                continue;
            const double width = distance_to_line(links[alongside[1]].point, links[alongside[0]].point, links[alongside[0]].dir);
            if (width < 1e-6)
                continue;
            rungs[p].side[0] = alongside[0];
            rungs[p].side[1] = alongside[1];
            rungs[p].width   = width;
            return true;
        }
        return false;
    };
    for (int p = 0; p < int(panels.size()); ++p)
        if (!find_sides(p, true))
            find_sides(p, false);
    in_strip.assign(num_faces, 0);
}

// Whether the strip carries on from the rung p across its given side: the rung there, or -1.
int BlendFinder::next_rung(int p, int side) const
{
    const Link &link = links[rungs[p].side[side]];
    const int   q    = link.other(p);
    if (std::abs(link.turn) >= min_angle || !is_rung(q))
        return -1;
    return (rungs[q].side[0] == rungs[p].side[side] || rungs[q].side[1] == rungs[p].side[side]) ? q : -1;
}

std::vector<Blend> BlendFinder::find_all()
{
    std::vector<Blend> out;
    std::vector<Strip> strips;
    std::vector<char>  walked(panels.size(), 0);
    for (int start = 0; start < int(panels.size()); ++start) {
        if (walked[start] || !is_rung(start))
            continue;
        // Back to where the row of rungs starts.
        int  first = start, side = 0;
        bool ring  = false;
        for (;;) {
            const int before = next_rung(first, side);
            if (before < 0)
                break;
            // The side of `before` that is not the one just crossed.
            side  = rungs[before].side[0] == rungs[first].side[side] ? 1 : 0;
            first = before;
            if (first == start) {
                ring = true;
                break;
            }
        }
        // And along it. `into` is the link the rung was entered through.
        std::vector<int> row{first};
        std::vector<int> row_links{rungs[first].side[side]};
        walked[first] = 1;
        for (int p = first, out_side = 1 - side;;) {
            row_links.push_back(rungs[p].side[out_side]);
            const int q = next_rung(p, out_side);
            if (q < 0 || walked[q])
                break;
            out_side = rungs[q].side[0] == rungs[p].side[out_side] ? 1 : 0;
            p        = q;
            row.push_back(p);
            walked[p] = 1;
        }
        // All the way around: the side of a cylinder, not a strip between two faces.
        if (ring)
            continue;

        // A rung far wider than the one next to it is a face between two strips.
        std::vector<char> wide(row.size(), 0);
        for (size_t i = 0; i < row.size(); ++i) {
            double narrowest = std::numeric_limits<double>::max();
            if (i > 0)
                narrowest = std::min(narrowest, rungs[row[i - 1]].width);
            if (i + 1 < row.size())
                narrowest = std::min(narrowest, rungs[row[i + 1]].width);
            wide[i] = rungs[row[i]].width > 3. * narrowest;
        }
        for (size_t from = 0; from < row.size();) {
            if (wide[from]) {
                ++from;
                continue;
            }
            size_t to = from;
            while (to + 1 < row.size() && !wide[to + 1])
                ++to;
            // The strip is row[from..to], between the links row_links[from] and row_links[to + 1].
            Blend blend;
            Strip strip;
            if (make(row, row_links, from, to, false, blend, &strip)) {
                out.emplace_back(std::move(blend));
                strips.emplace_back(std::move(strip));
            }
            from = to + 1;
        }
    }
    join_loops(out, strips);
    return out;
}

void BlendFinder::join_loops(std::vector<Blend> &blends, std::vector<Strip> &strips) const
{
    // The strip each rung belongs to, and with that the strips each strip ends in.
    std::vector<int> strip_of(panels.size(), -1);
    for (int i = 0; i < int(strips.size()); ++i)
        for (int p : strips[i].rungs)
            strip_of[p] = i;
    std::vector<std::vector<int>> next_to(strips.size());
    std::vector<char>             all_strips(strips.size(), 1);
    for (int i = 0; i < int(strips.size()); ++i)
        for (int p : strips[i].ends) {
            const int other = strip_of[p];
            if (other < 0 || other == i)
                all_strips[i] = 0;
            else if (std::find(next_to[i].begin(), next_to[i].end(), other) == next_to[i].end())
                next_to[i].push_back(other);
        }
    auto in_loop = [&](int i) { return all_strips[i] && next_to[i].size() == 2 && !blends[i].restorable(); };

    std::vector<char>  joined(strips.size(), 0);
    std::vector<Blend> loops;
    for (int start = 0; start < int(strips.size()); ++start) {
        if (joined[start] || !in_loop(start))
            continue;
        std::vector<int> loop{start};
        bool closes = false;
        for (int before = -1, at = start;;) {
            const int next = next_to[at][0] != before ? next_to[at][0] : next_to[at][1];
            if (next == start) {
                closes = true;
                break;
            }
            const Blend &b = blends[next];
            if (!in_loop(next) || std::find(loop.begin(), loop.end(), next) != loop.end() || b.profile != blends[start].profile ||
                b.edge.convex != blends[start].edge.convex || std::abs(b.size - blends[start].size) > 0.02 * blends[start].size)
                break;
            loop.push_back(next);
            before = at;
            at     = next;
        }
        if (!closes || loop.size() < 3)
            continue;
        const size_t count = loop.size();
        // The same face first in all of them.
        for (size_t k = 1; k < count; ++k) {
            Strip       &s    = strips[loop[k]];
            const Strip &prev = strips[loop[k - 1]];
            if (s.na.dot(prev.na) + s.nb.dot(prev.nb) < s.na.dot(prev.nb) + s.nb.dot(prev.na)) {
                std::swap(s.pa, s.pb);
                std::swap(s.na, s.nb);
            }
        }
        // Where the edge of each meets the edge of the one before: the vertices of the loop.
        std::vector<Vec3d> joints(count);
        bool               meet = true;
        for (size_t k = 0; k < count && meet; ++k) {
            const Strip &s = strips[loop[k]];
            const Strip &t = strips[loop[(k + count - 1) % count]];
            // The points of the two lines nearest to each other.
            const Vec3d  w = s.on_edge - t.on_edge;
            const double b = s.dir.dot(t.dir), d = s.dir.dot(w), e = t.dir.dot(w);
            const double denom = 1. - b * b;
            meet = denom > 1e-9;
            if (meet) {
                const Vec3d on_s = s.on_edge + ((b * e - d) / denom) * s.dir;
                const Vec3d on_t = t.on_edge + ((e - b * d) / denom) * t.dir;
                meet      = (on_s - on_t).norm() < 1e-2;
                joints[k] = 0.5 * (on_s + on_t);
            }
        }
        if (!meet)
            continue;

        Blend out;
        out.profile = blends[start].profile;
        SharpEdge &edge = out.edge;
        edge.closed      = true;
        edge.convex      = blends[start].edge.convex;
        edge.max_setback = std::numeric_limits<double>::max();
        for (size_t k = 0; k < count; ++k) {
            const Blend &b = blends[loop[k]];
            const Strip &s = strips[loop[k]];
            out.size  += b.size / double(count);
            out.size2 += b.size2 / double(count);
            out.facets.insert(out.facets.end(), b.facets.begin(), b.facets.end());
            edge.path.emplace_back(joints[k]);
            edge.path_n1.emplace_back(s.na);
            edge.path_n2.emplace_back(s.nb);
            edge.max_setback = std::min(edge.max_setback, b.edge.max_setback);
            joined[loop[k]]  = 1;
        }
        edge.a     = edge.path.front();
        edge.b     = edge.path.back();
        edge.n1    = edge.path_n1.front();
        edge.n2    = edge.path_n2.front();
        edge.angle = std::acos(std::clamp(edge.n1.dot(edge.n2), -1., 1.));

        // What makes it sharp: in every strip its two faces carried on to its piece of the loop.
        bool usable = edge.convex;
        std::vector<Vec3i32> facets;
        for (size_t k = 0; k < count && usable; ++k) {
            const Strip &s      = strips[loop[k]];
            const int    from   = -1 - int(k);
            const int    to     = -1 - int((k + 1) % count);
            const Vec3d &to_pt  = joints[(k + 1) % count];
            auto at = [&](int v) { return v >= 0 ? point(v) : joints[-1 - v]; };
            for (int side = 0; side < 2 && usable; ++side) {
                const int    panel  = side == 0 ? s.pa : s.pb;
                const Vec3d &normal = side == 0 ? s.na : s.nb;
                // The end of the border along this face that is at the far joint.
                int    far      = -1;
                bool   towards  = false;
                double nearest  = std::numeric_limits<double>::max();
                const size_t first = facets.size();
                for (const Border &b : s.border) {
                    if (b.panel != panel)
                        continue;
                    facets.emplace_back(b.va, b.vb, from);
                    for (int v : {b.va, b.vb})
                        if (const double d = (point(v) - to_pt).norm(); d < nearest) {
                            nearest = d;
                            far     = v;
                            towards = v == b.vb;
                        }
                }
                if (far < 0) {
                    usable = false;
                    break;
                }
                facets.emplace_back(towards ? Vec3i32(far, to, from) : Vec3i32(to, far, from));
                for (size_t i = first; i < facets.size() && usable; ++i) {
                    const Vec3i32 &f = facets[i];
                    const Vec3d    n = (at(f[1]) - at(f[0])).cross(at(f[2]) - at(f[0]));
                    usable = n.norm() > 1e-9 && n.normalized().dot(normal) > 0.99;
                }
            }
        }
        if (usable) {
            out.patch_points = joints;
            out.patch_facets = std::move(facets);
            out.patch_gained = out.patch_facets.size();
        }
        loops.emplace_back(std::move(out));
    }
    // The strips that went into a loop are no blends of their own.
    size_t kept = 0;
    for (size_t i = 0; i < blends.size(); ++i)
        if (!joined[i]) {
            if (kept != i)
                blends[kept] = std::move(blends[i]);
            ++kept;
        }
    blends.resize(kept);
    for (Blend &loop : loops)
        blends.emplace_back(std::move(loop));
}

bool BlendFinder::fill_outline(const std::vector<std::pair<int, int>> &outline, const std::vector<std::pair<int, int>> &fresh, const Vec3d &normal,
                               const Vec3d *extra, std::vector<Vec3i32> &out, double &area) const
{
    area = 0.;
    if (outline.empty())
        return true;
    auto at = [&](int v) { return v >= 0 ? point(v) : extra[-1 - v]; };
    // Flat, seen against the normal.
    const Vec3d u      = normal.unitOrthogonal();
    const Vec3d v      = normal.cross(u);
    const Vec3d origin = at(outline.front().first);
    std::unordered_map<int, uint32_t> index;
    std::vector<int>                  ids;
    std::vector<Vec2d>                flat;
    auto local = [&](int id) {
        const auto [it, is_new] = index.try_emplace(id, uint32_t(ids.size()));
        if (is_new) {
            ids.push_back(id);
            const Vec3d d = at(id) - origin;
            flat.emplace_back(d.dot(u), d.dot(v));
        }
        return it->second;
    };
    auto cross = [](const Vec2d &a, const Vec2d &b) { return a.x() * b.y() - a.y() * b.x(); };
    Triangulation::HalfEdges edges;
    for (const std::pair<int, int> &e : outline) {
        const uint32_t from = local(e.first);
        const uint32_t to   = local(e.second);
        edges.emplace_back(from, to);
        area += 0.5 * cross(flat[from], flat[to]);
    }
    if (area < 1e-9)
        return false;
    std::sort(edges.begin(), edges.end());
    if (std::adjacent_find(edges.begin(), edges.end()) != edges.end())
        return false;
    for (const Triangulation::HalfEdge &e : edges)
        if (e.first == e.second || std::binary_search(edges.begin(), edges.end(), Triangulation::HalfEdge(e.second, e.first)))
            return false;
    Points points;
    for (const Vec2d &p : flat)
        points.emplace_back(coord_t(std::llround(scale_(p.x()))), coord_t(std::llround(scale_(p.y()))));
    {
        Points sorted = points;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            return false;
    }
    for (const std::pair<int, int> &e : fresh) {
        const auto from = index.find(e.first);
        const auto to   = index.find(e.second);
        if (from == index.end() || to == index.end())
            continue;
        const Vec2d &a = flat[from->second];
        const Vec2d  d = flat[to->second] - a;
        // No vertex on it.
        for (uint32_t i = 0; i < uint32_t(flat.size()); ++i) {
            if (i == from->second || i == to->second)
                continue;
            const double along = (flat[i] - a).dot(d) / d.squaredNorm();
            if (along > 0. && along < 1. && std::abs(cross(d, flat[i] - a)) / d.norm() < 1e-6)
                return false;
        }
        // No edge across it.
        for (const Triangulation::HalfEdge &o : edges) {
            if (o.first == from->second || o.first == to->second || o.second == from->second || o.second == to->second)
                continue;
            const Vec2d &c = flat[o.first];
            const Vec2d  f = flat[o.second] - c;
            const double s1 = cross(d, c - a), s2 = cross(d, flat[o.second] - a);
            const double t1 = cross(f, a - c), t2 = cross(f, flat[to->second] - c);
            if ((s1 > 0.) != (s2 > 0.) && (t1 > 0.) != (t2 > 0.))
                return false;
        }
    }
    Triangulation::Indices triangles;
    try {
        triangles = Triangulation::triangulate(points, edges);
    } catch (const std::exception &) {
        return false;
    }
    double covered = 0.;
    for (const Vec3i32 &t : triangles) {
        for (int i = 0; i < 3; ++i)
            if (t[i] < 0 || t[i] >= int(ids.size()))
                return false;
        const double a = 0.5 * cross(flat[t[1]] - flat[t[0]], flat[t[2]] - flat[t[0]]);
        if (a < 0.)
            return false;
        covered += a;
    }
    // All of it and nothing else.
    if (std::abs(covered - area) > 1e-7 * (1. + area))
        return false;
    for (const Vec3i32 &t : triangles)
        out.emplace_back(ids[t[0]], ids[t[1]], ids[t[2]]);
    return true;
}

// Making an inside edge sharp takes away what fills it. The two faces of the edge gain what the
// strip covered, as at an outside edge. The faces at the ends of the strip give up a piece: the
// cross section of what is taken away. Each of them is made anew to its outline, with the
// border it had with the strip replaced by the two lines to the end of the edge. One that is
// nothing but that cross section, the end of a filling that stops short of the end of the edge,
// goes altogether.
bool BlendFinder::inside_patch(int pa, int pb, const int end_panels[2], const Vec3d corner[2], const std::vector<Border> &border, Blend &blend) const
{
    using Edge = std::pair<int, int>;
    const std::vector<Vec3i32> &faces = its.indices;
    // The outlines of what the two faces gain: so far where they met the strip.
    std::vector<Edge>       gain[2];
    std::unordered_set<int> on_a;
    for (const Border &b : border)
        if (b.panel == pa) {
            gain[0].emplace_back(b.va, b.vb);
            on_a.insert(b.va);
            on_a.insert(b.vb);
        } else if (b.panel == pb)
            gain[1].emplace_back(b.va, b.vb);

    std::vector<Vec3i32> end_facets;
    std::vector<int>     replaced;
    int                  at_corner[2]{-1, -1};
    for (int e = 0; e < 2; ++e) {
        const Panel &panel = panels[end_panels[e]];
        std::map<Edge, int> outline;
        double              area_before = 0.;
        for (int f : panel.facets) {
            area_before += 0.5 * (point(faces[f][1]) - point(faces[f][0])).cross(point(faces[f][2]) - point(faces[f][0])).norm();
            for (int i = 0; i < 3; ++i) {
                const int g = neighbors[f][i];
                if (g < 0)
                    return false;
                if (panel_of[g] != end_panels[e])
                    ++outline[{faces[f][i], faces[f][(i + 1) % 3]}];
            }
        }
        // Without where it met the strip: one row of edges, from x to y.
        std::unordered_map<int, int> degree;
        for (const Border &b : border)
            if (b.panel == end_panels[e]) {
                const auto it = outline.find({b.vb, b.va});
                if (it == outline.end())
                    return false;
                if (--it->second == 0)
                    outline.erase(it);
                ++degree[b.vb];
                --degree[b.va];
            }
        int x = -1, y = -1;
        for (const auto &[vertex, d] : degree) {
            if (d == 0)
                continue;
            int &end = d > 0 ? x : y;
            if (std::abs(d) != 1 || end >= 0)
                return false;
            end = vertex;
        }
        if (x < 0 || y < 0)
            return false;
        // The end of the edge: a vertex of the face if there is one.
        std::vector<int> vertices;
        for (const auto &[edge, count] : outline) {
            vertices.push_back(edge.first);
            vertices.push_back(edge.second);
        }
        std::sort(vertices.begin(), vertices.end());
        vertices.erase(std::unique(vertices.begin(), vertices.end()), vertices.end());
        int    c       = -1 - e;
        double nearest = 1e-3;
        for (int vertex : vertices)
            if (const double d = (point(vertex) - corner[e]).norm(); d < nearest) {
                nearest = d;
                c       = vertex;
            }
        if (c == x || c == y)
            return false;
        auto at = [&](int vertex) { return vertex >= 0 ? point(vertex) : corner[-1 - vertex]; };
        // From one vertex straight to another, by way of the vertices of the outline in between.
        auto through = [&](int from, int to) {
            const Vec3d  start  = at(from);
            const double length = (at(to) - start).norm();
            const Vec3d  along  = (at(to) - start) / length;
            std::vector<std::pair<double, int>> between;
            for (int vertex : vertices) {
                if (vertex == from || vertex == to)
                    continue;
                const double t = (point(vertex) - start).dot(along);
                if (t > 1e-4 && t < length - 1e-4 && distance_to_line(point(vertex), start, along) < 1e-4)
                    between.emplace_back(t, vertex);
            }
            std::sort(between.begin(), between.end());
            std::vector<Edge> out;
            int               last = from;
            for (const auto &[t, vertex] : between) {
                out.emplace_back(last, vertex);
                last = vertex;
            }
            out.emplace_back(last, to);
            return out;
        };
        if ((at(c) - at(x)).norm() < 1e-4 || (at(c) - at(y)).norm() < 1e-4)
            return false;
        const std::vector<Edge> to_corner   = through(x, c);
        const std::vector<Edge> from_corner = through(c, y);
        std::vector<Edge>       fresh       = to_corner;
        fresh.insert(fresh.end(), from_corner.begin(), from_corner.end());
        for (const Edge &edge : fresh)
            ++outline[edge];
        // An edge that now runs both ways is none.
        std::vector<Edge> rest;
        for (const auto &[edge, count] : outline) {
            const auto back = outline.find({edge.second, edge.first});
            for (int k = back == outline.end() ? 0 : back->second; k < count; ++k)
                rest.push_back(edge);
        }
        double area = 0.;
        if (!fill_outline(rest, fresh, panel.normal, corner, end_facets, area))
            return false;
        // It has to give up a piece. Where it would gain one it is no end of the edge, but a
        // strip that goes on around a bend.
        if (area > area_before - 1e-9)
            return false;
        replaced.insert(replaced.end(), panel.facets.begin(), panel.facets.end());
        // The two lines are borders of the two faces of the edge as well.
        const bool x_on_a = on_a.count(x) > 0;
        if (x_on_a == (on_a.count(y) > 0))
            return false;
        for (const Edge &edge : to_corner)
            gain[x_on_a ? 0 : 1].emplace_back(edge.second, edge.first);
        for (const Edge &edge : from_corner)
            gain[x_on_a ? 1 : 0].emplace_back(edge.second, edge.first);
        at_corner[e] = c;
    }

    std::vector<Vec3i32> gained;
    for (int side = 0; side < 2; ++side) {
        // Closed by the edge itself, from the end the outline runs into to the one it leaves.
        std::unordered_map<int, int> degree;
        for (const Edge &edge : gain[side]) {
            ++degree[edge.first];
            --degree[edge.second];
        }
        int from = -1, to = -1;
        for (int e = 0; e < 2; ++e) {
            const auto it = degree.find(at_corner[e]);
            if (it == degree.end() || std::abs(it->second) != 1)
                return false;
            (it->second < 0 ? from : to) = e;
        }
        if (from < 0 || to < 0)
            return false;
        gain[side].emplace_back(at_corner[from], at_corner[to]);
        double area = 0.;
        if (!fill_outline(gain[side], {}, panels[side == 0 ? pa : pb].normal, corner, gained, area))
            return false;
    }

    // What is put in has to have the border of what it replaces.
    std::map<Edge, int> balance;
    auto add = [&balance](const Vec3i32 &f, int sign) {
        for (int i = 0; i < 3; ++i) {
            const int v0 = f[i], v1 = f[(i + 1) % 3];
            balance[{std::min(v0, v1), std::max(v0, v1)}] += v0 < v1 ? sign : -sign;
        }
    };
    for (int f : blend.facets)
        add(faces[f], 1);
    for (int f : replaced)
        add(faces[f], 1);
    for (const Vec3i32 &f : gained)
        add(f, -1);
    for (const Vec3i32 &f : end_facets)
        add(f, -1);
    for (const auto &[edge, count] : balance)
        if (count != 0)
            return false;

    blend.patch_points = {corner[0], corner[1]};
    blend.patch_gained = gained.size();
    blend.patch_facets = std::move(gained);
    blend.patch_facets.insert(blend.patch_facets.end(), end_facets.begin(), end_facets.end());
    blend.replaced     = std::move(replaced);
    return true;
}

bool BlendFinder::make(const std::vector<int> &row, const std::vector<int> &row_links, size_t begin, size_t end, bool asked_for, Blend &blend,
                       Strip *strip)
{
    const std::vector<Vec3i32> &faces = its.indices;
    const Link &link_a = links[row_links[begin]];
    const Link &link_b = links[row_links[end + 1]];
    const int   pa     = link_a.other(row[begin]);
    const int   pb     = link_b.other(row[end]);
    if (pa == pb)
        return false;
    const Vec3d &na = panels[pa].normal;
    const Vec3d &nb = panels[pb].normal;
    const double angle = std::acos(std::clamp(na.dot(nb), -1., 1.));
    double turn = 0.;
    bool   one_way = true;
    for (size_t i = begin; i <= end + 1; ++i) {
        const double t = links[row_links[i]].turn;
        turn += t;
        one_way = one_way && (t > 0.) == (link_a.turn > 0.);
    }
    // The strip has to turn the surface from the one face to the other, no more and no less.
    if (std::abs(turn) < min_angle || std::abs(turn) > Geometry::deg2rad(170.) || std::abs(std::abs(turn) - angle) > Geometry::deg2rad(3.))
        return false;
    const bool gentle_a = std::abs(link_a.turn) < min_angle;
    const bool gentle_b = std::abs(link_b.turn) < min_angle;
    if (gentle_a != gentle_b && !asked_for)
        return false;
    const size_t count = end - begin + 1;
    // Running smoothly into both faces: a fillet, if it is made of enough flats to tell.
    if (gentle_a && (count < 2 || !one_way) && !asked_for)
        return false;

    // The edge the two faces meet in.
    const Vec3d dir = na.cross(nb).normalized();
    if (std::abs(dir.dot(link_a.dir)) < 0.999 || std::abs(dir.dot(link_b.dir)) < 0.999)
        return false;
    Vec3d on_edge;
    if (!planes_meet(na, link_a.point, nb, link_b.point, dir, link_a.point, on_edge))
        return false;
    const double reach_a = distance_to_line(link_a.point, on_edge, dir);
    const double reach_b = distance_to_line(link_b.point, on_edge, dir);
    if (reach_a < 1e-4 || reach_b < 1e-4)
        return false;
    // In each face, square to the edge, from the edge to where the strip starts.
    const Vec3d ta = (link_a.point - on_edge - (link_a.point - on_edge).dot(dir) * dir).normalized();
    const Vec3d tb = (link_b.point - on_edge - (link_b.point - on_edge).dot(dir) * dir).normalized();
    const int   seed_a = link_a.p == pa ? link_a.facet_p : link_a.facet_q;
    const int   seed_b = link_b.p == pb ? link_b.facet_p : link_b.facet_q;
    const double face_a = face_reach(its, neighbors, seed_a, na, on_edge, ta, reach_scratch);
    const double face_b = face_reach(its, neighbors, seed_b, nb, on_edge, tb, reach_scratch);
    // A flat between two sharp edges is a chamfer only when it is the narrow one of the
    // three: otherwise every side of a prism would be the chamfer of its neighbours.
    // Nor is it one where the two faces are nearly back to back: that is the land a chamfer
    // next to it left, or the side of a plate.
    if (!gentle_a && !asked_for && angle > Geometry::deg2rad(120.))
        return false;
    if (!gentle_a && !asked_for) {
        const double chord = (reach_a * ta - reach_b * tb).norm();
        if (chord > 0.9 * std::min(face_a - reach_a, face_b - reach_b))
            return false;
    }

    for (size_t i = begin; i <= end; ++i)
        blend.facets.insert(blend.facets.end(), panels[row[i]].facets.begin(), panels[row[i]].facets.end());
    double along_min = std::numeric_limits<double>::max(), along_max = std::numeric_limits<double>::lowest();
    for (int f : blend.facets) {
        in_strip[f] = 1;
        for (int i = 0; i < 3; ++i) {
            const double at = (point(faces[f][i]) - on_edge).dot(dir);
            along_min = std::min(along_min, at);
            along_max = std::max(along_max, at);
        }
    }
    SharpEdge &edge = blend.edge;
    edge.a           = on_edge + along_min * dir;
    edge.b           = on_edge + along_max * dir;
    edge.n1          = na;
    edge.n2          = nb;
    edge.angle       = angle;
    edge.convex      = turn > 0.;
    edge.max_setback = std::min(face_a, face_b);
    if (gentle_a && gentle_b && one_way) {
        blend.profile = Profile::Fillet;
        blend.size    = 0.5 * (reach_a + reach_b) / std::tan(0.5 * angle);
    } else {
        // A cove bends the other way than the edge it was cut into.
        const bool scooped = count > 1 && (links[row_links[begin + 1]].turn > 0.) != edge.convex;
        blend.profile = scooped ? Profile::Cove : Profile::Chamfer;
        blend.size    = reach_a;
        if (!scooped && std::abs(reach_b - reach_a) > 0.01 * reach_a)
            blend.size2 = reach_b;
    }

    // What makes the edge sharp again.
    // The border of the strip, each edge the way the strip has it, sorted by the panel across.
    std::vector<Border> border;
    std::vector<int>    ends;
    bool usable = true;
    for (int f : blend.facets)
        for (int i = 0; i < 3; ++i) {
            const int g = neighbors[f][i];
            if (g >= 0 && in_strip[g])
                continue;
            const int across = g >= 0 ? panel_of[g] : -1;
            if (across < 0)
                usable = false;
            else if (across != pa && across != pb && std::find(ends.begin(), ends.end(), across) == ends.end())
                ends.push_back(across);
            border.push_back({faces[f][i], faces[f][(i + 1) % 3], across});
        }
    for (int f : blend.facets)
        in_strip[f] = 0;
    if (strip != nullptr) {
        strip->rungs.assign(row.begin() + begin, row.begin() + end + 1);
        strip->pa      = pa;
        strip->pb      = pb;
        strip->na      = na;
        strip->nb      = nb;
        strip->on_edge = on_edge;
        strip->dir     = dir;
        strip->border  = border;
        strip->ends    = ends;
    }
    usable = usable && ends.size() == 2;
    const int end_panels[2]{usable ? ends[0] : -1, usable ? ends[1] : -1};
    Vec3d corner[2];
    for (int e = 0; e < 2 && usable; ++e) {
        const int f = panels[end_panels[e]].facets.front();
        usable = planes_meet(na, link_a.point, nb, link_b.point, panels[end_panels[e]].normal, point(faces[f][0]), corner[e]);
    }
    if (usable && !edge.convex) {
        if (inside_patch(pa, pb, end_panels, corner, border, blend)) {
            const bool forward = (corner[1] - corner[0]).dot(dir) > 0.;
            edge.a = corner[forward ? 0 : 1];
            edge.b = corner[forward ? 1 : 0];
        }
    } else if (usable) {
        // Every edge of the border is joined to the end of the new edge its face runs to.
        // The two faces along the strip run to both ends: they get one facet more.
        auto expected = [&](int panel) { return panels[panel].normal; };
        std::vector<std::pair<Vec3i32, int>> facets; // with the panel each lies in
        for (const Border &b : border) {
            const int to = b.panel == end_panels[1] ? -2 : -1;
            facets.push_back({Vec3i32(b.va, b.vb, to), b.panel});
        }
        for (int panel : {pa, pb}) {
            // The vertex where the border along this face reaches the second end, and
            // whether the border runs towards it or away from it.
            int  at = -1;
            bool towards = false;
            for (const Border &b : border)
                if (b.panel == panel)
                    for (const Border &e : border)
                        if (e.panel == end_panels[1]) {
                            if (b.vb == e.va) {
                                at      = b.vb;
                                towards = true;
                            } else if (b.va == e.vb) {
                                at      = b.va;
                                towards = false;
                            }
                        }
            if (at < 0) {
                usable = false;
                break;
            }
            facets.push_back({towards ? Vec3i32(at, -2, -1) : Vec3i32(-2, at, -1), panel});
        }
        auto at = [&](int v) { return v >= 0 ? point(v) : corner[-1 - v]; };
        for (size_t i = 0; i < facets.size() && usable; ++i) {
            const Vec3i32 &f = facets[i].first;
            const Vec3d    n = (at(f[1]) - at(f[0])).cross(at(f[2]) - at(f[0]));
            // Each has to lie in its face, the right way up.
            usable = n.norm() > 1e-9 && n.normalized().dot(expected(facets[i].second)) > 0.99;
        }
        if (usable) {
            blend.patch_points = {corner[0], corner[1]};
            for (const auto &facet : facets)
                blend.patch_facets.emplace_back(facet.first);
            blend.patch_gained = blend.patch_facets.size();
            // The edge ends where the faces at the ends of the strip cut it.
            const bool forward = (corner[1] - corner[0]).dot(dir) > 0.;
            edge.a = corner[forward ? 0 : 1];
            edge.b = corner[forward ? 1 : 0];
        }
    }
    return true;
}

} // namespace

std::vector<Blend> find_blends(const indexed_triangle_set &its, double min_angle_deg)
{
    if (its.indices.empty())
        return {};
    return BlendFinder(its, min_angle_deg).find_all();
}

bool blend_between(const indexed_triangle_set &its, int facet_a, int facet_b, Blend &out, std::string *error, double min_angle_deg)
{
    auto fail = [error](const std::string &msg) {
        if (error != nullptr)
            *error = msg;
        return false;
    };
    const int num_faces = int(its.indices.size());
    if (facet_a < 0 || facet_b < 0 || facet_a >= num_faces || facet_b >= num_faces)
        return fail(_u8L("Pick two faces of the same part."));
    BlendFinder finder(its, min_angle_deg);
    const int pa = finder.panel_of[facet_a];
    const int pb = finder.panel_of[facet_b];
    if (pa < 0 || pb < 0 || pa == pb)
        return fail(_u8L("Pick two different flat faces."));
    const Vec3d cross = finder.panels[pa].normal.cross(finder.panels[pb].normal);
    if (cross.norm() < 1e-3)
        return fail(_u8L("The two faces are parallel, they do not meet in an edge."));
    const Vec3d dir = cross.normalized();

    // The shortest row of panels from the one face to the other whose sides all run the way
    // the edge of the two faces does.
    std::vector<int> came_by(finder.panels.size(), -1); // the link each panel was reached through
    std::vector<int> queue{pa};
    came_by[pa] = -2;
    for (size_t at = 0; at < queue.size() && came_by[pb] == -1; ++at) {
        const int p = queue[at];
        for (int l : finder.links_at[p]) {
            const Link &link = finder.links[l];
            const int   q    = link.other(p);
            if (came_by[q] != -1 || !link.straight || std::abs(link.dir.dot(dir)) < 0.999)
                continue;
            came_by[q] = l;
            queue.push_back(q);
        }
    }
    if (came_by[pb] == -1)
        return fail(_u8L("There is no strip of surface that runs from the one face to the other along the edge they would meet in."));
    std::vector<int> row, row_links;
    for (int p = pb; p != pa; p = finder.links[came_by[p]].other(p)) {
        row_links.push_back(came_by[p]);
        if (p != pb)
            row.push_back(p);
    }
    if (row.empty())
        return fail(_u8L("The two faces meet in an edge already: select that edge."));
    Blend blend;
    if (!finder.make(row, row_links, 0, row.size() - 1, true, blend))
        return fail(_u8L("What is between the two faces cannot be taken for the shape of one edge."));
    out = std::move(blend);
    return true;
}

bool takes_in(const Blend &blend, const EdgeShape &shape)
{
    // The same profile all along the edge, and no smaller.
    if (shape.profile != blend.profile || shape.size < blend.size - 1e-6 || shape.inset_start > 0. || shape.inset_end > 0. ||
        shape.transition_start > 0. || shape.transition_end > 0. || (shape.end_size > 0. && shape.end_size < blend.size - 1e-6) ||
        shape.max_overhang_deg > 0.)
        return false;
    return blend.profile != Profile::Chamfer ||
           (shape.size2 > 0. ? shape.size2 : shape.size) >= (blend.size2 > 0. ? blend.size2 : blend.size) - 1e-6;
}

bool restore_edges(indexed_triangle_set &its, const std::vector<Blend> &blends, std::string *error)
{
    auto fail = [error](const std::string &msg) {
        if (error != nullptr)
            *error = msg;
        return false;
    };
    indexed_triangle_set result = its;
    std::vector<char>    removed(its.indices.size(), 0);
    for (const Blend &blend : blends) {
        if (!blend.restorable())
            return fail(_u8L("A selected edge cannot be made sharp again, it can only be made larger."));
        const int base = int(result.vertices.size());
        for (const Vec3d &p : blend.patch_points)
            result.vertices.emplace_back(p.cast<float>());
        for (int f : blend.facets) {
            if (f < 0 || f >= int(removed.size()) || removed[f])
                return fail(_u8L("A selected edge cannot be made sharp again."));
            removed[f] = 1;
        }
        for (int f : blend.replaced) {
            if (f < 0 || f >= int(removed.size()))
                return fail(_u8L("A selected edge cannot be made sharp again."));
            // Two of them end in one face, and each has that face made anew for itself only.
            if (removed[f])
                return fail(_u8L("Two of the selected inside edges end in the same face. Change them one at a time."));
            removed[f] = 1;
        }
        for (const Vec3i32 &f : blend.patch_facets) {
            stl_triangle_vertex_indices facet;
            for (int i = 0; i < 3; ++i)
                facet[i] = f[i] >= 0 ? f[i] : base - 1 - f[i];
            result.indices.emplace_back(facet);
        }
    }
    size_t kept = 0;
    for (size_t f = 0; f < result.indices.size(); ++f)
        if (f >= removed.size() || !removed[f])
            result.indices[kept++] = result.indices[f];
    result.indices.resize(kept);
    its_compactify_vertices(result);

    // Still closed: every edge once in each direction.
    std::unordered_map<uint64_t, int> balance;
    balance.reserve(result.indices.size() * 3 / 2);
    for (const stl_triangle_vertex_indices &face : result.indices)
        for (int i = 0; i < 3; ++i) {
            const int v0 = face[i], v1 = face[(i + 1) % 3];
            balance[edge_key(v0, v1)] += v0 < v1 ? 1 : 1 << 16;
        }
    for (const auto &[key, count] : balance)
        if (count != 1 + (1 << 16))
            return fail(_u8L("A selected edge cannot be made sharp again."));
    its = std::move(result);
    return true;
}

bool apply(indexed_triangle_set &its, const std::vector<EdgeCut> &edges, const std::vector<CornerCut> &corners, const std::vector<BlendCut> &blends,
           int segments, std::string *error, const std::function<bool()> &canceled)
{
    std::vector<EdgeCut> all = edges;
    std::vector<Blend>   to_restore;
    for (const BlendCut &cut : blends) {
        const Blend &blend = cut.blend;
        if (cut.remove_only || !takes_in(blend, cut.shape))
            to_restore.push_back(blend);
        if (!cut.remove_only)
            all.push_back({blend.edge, cut.shape});
    }
    indexed_triangle_set result = its;
    if (!to_restore.empty() && !restore_edges(result, to_restore, error))
        return false;
    if ((!all.empty() || !corners.empty()) && !apply(result, all, corners, segments, error, canceled))
        return false;
    its = std::move(result);
    return true;
}

} // namespace EdgeFillet
} // namespace Slic3r
