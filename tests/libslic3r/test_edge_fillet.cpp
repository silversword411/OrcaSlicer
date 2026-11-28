#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "libslic3r/EdgeFillet.hpp"
#include "libslic3r/Point.hpp"
#include "libslic3r/TriangleMesh.hpp"
#include "libslic3r/libslic3r.h"

using namespace Slic3r;
using Catch::Matchers::WithinAbs;

namespace {

// its_volume() adds up in single precision, which is too coarse for a mesh of many small facets.
double volume(const indexed_triangle_set &its)
{
    double vol = 0.;
    for (const stl_triangle_vertex_indices &f : its.indices)
        vol += its.vertices[f[0]].cast<double>().dot(its.vertices[f[1]].cast<double>().cross(its.vertices[f[2]].cast<double>())) / 6.;
    return vol;
}

// One size and profile for everything, the way most of the tests want it.
EdgeFillet::EdgeShape plain(double size, EdgeFillet::Profile profile)
{
    EdgeFillet::EdgeShape shape;
    shape.size    = size;
    shape.profile = profile;
    return shape;
}

std::vector<EdgeFillet::EdgeCut> cuts(const std::vector<EdgeFillet::SharpEdge> &edges, double size, EdgeFillet::Profile profile)
{
    std::vector<EdgeFillet::EdgeCut> out;
    for (const EdgeFillet::SharpEdge &edge : edges)
        out.push_back({edge, plain(size, profile)});
    return out;
}

std::vector<EdgeFillet::CornerCut> cuts(const std::vector<EdgeFillet::Corner> &corners, double size, EdgeFillet::Profile profile)
{
    std::vector<EdgeFillet::CornerCut> out;
    for (const EdgeFillet::Corner &corner : corners)
        out.push_back({corner, size, profile});
    return out;
}

bool apply(indexed_triangle_set &its, const std::vector<EdgeFillet::SharpEdge> &edges, double size, EdgeFillet::Profile profile, int segments = 16,
           std::string *error = nullptr, const std::vector<EdgeFillet::Corner> &corners = {}, const std::function<bool()> &canceled = {})
{
    return EdgeFillet::apply(its, cuts(edges, size, profile), cuts(corners, size, profile), segments, error, canceled);
}

bool check(const std::vector<EdgeFillet::SharpEdge> &edges, const std::vector<EdgeFillet::Corner> &corners, double size, EdgeFillet::Profile profile,
           int segments = 16, std::string *error = nullptr, const std::function<bool()> &canceled = {})
{
    return EdgeFillet::check(cuts(edges, size, profile), cuts(corners, size, profile), segments, error, canceled);
}

std::vector<indexed_triangle_set> make_cutters(const EdgeFillet::SharpEdge &edge, double size, EdgeFillet::Profile profile, int segments = 16)
{
    return EdgeFillet::make_cutters(edge, plain(size, profile), segments);
}

indexed_triangle_set make_cutter(const EdgeFillet::SharpEdge &edge, double size, EdgeFillet::Profile profile, int segments = 16)
{
    return EdgeFillet::make_cutter(edge, plain(size, profile), segments);
}

// The vertical edge of a 20 mm cube at x = 20, y = 20.
EdgeFillet::SharpEdge corner_edge(const std::vector<EdgeFillet::SharpEdge> &edges)
{
    for (const EdgeFillet::SharpEdge &e : edges)
        if (std::abs(e.a.x() - 20.) < 1e-6 && std::abs(e.a.y() - 20.) < 1e-6 && std::abs(e.b.x() - 20.) < 1e-6 && std::abs(e.b.y() - 20.) < 1e-6)
            return e;
    FAIL("corner edge not found");
    return {};
}

} // namespace

TEST_CASE("A cube has twelve straight convex edges", "[EdgeFillet]")
{
    const indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    const std::vector<EdgeFillet::SharpEdge> edges = EdgeFillet::find_sharp_edges(cube);

    REQUIRE(edges.size() == 12);
    for (const EdgeFillet::SharpEdge &e : edges) {
        CHECK(e.convex);
        CHECK_THAT(e.length(), WithinAbs(20., 1e-6));
        CHECK_THAT(e.angle, WithinAbs(PI / 2., 1e-6));
        CHECK_THAT(e.max_setback, WithinAbs(20., 1e-6));
    }
}

TEST_CASE("The rims of a cylinder are closed curved edges", "[EdgeFillet]")
{
    indexed_triangle_set cylinder = its_make_cylinder(10., 20.);
    const std::vector<EdgeFillet::SharpEdge> edges = EdgeFillet::find_sharp_edges(cylinder);
    REQUIRE(edges.size() == 2);
    for (const EdgeFillet::SharpEdge &e : edges) {
        CHECK(e.curved());
        CHECK(e.closed);
        CHECK(e.convex);
        CHECK_THAT(e.length(), WithinAbs(2. * PI * 10., 0.05));
    }

    // Round one rim. What goes is the corner outside a quarter circle, turned around the axis.
    const double before = volume(cylinder);
    std::string error;
    REQUIRE(apply(cylinder, {edges.front()}, 2., EdgeFillet::Profile::Fillet, 32, &error));
    INFO(error);
    const double r = 2.;
    const double area = r * r * (1. - PI / 4.);
    const double centroid = r * (5. / 6. - PI / 4.) / (1. - PI / 4.); // from the rim inwards
    CHECK_THAT(before - volume(cylinder), WithinAbs(2. * PI * (10. - centroid) * area, 0.5));
}

TEST_CASE("A chamfer removes a triangular prism", "[EdgeFillet]")
{
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    const EdgeFillet::SharpEdge edge = corner_edge(EdgeFillet::find_sharp_edges(cube));

    std::string error;
    REQUIRE(apply(cube, {edge}, 2., EdgeFillet::Profile::Chamfer, 16, &error));
    INFO(error);
    // 2 x 2 right triangle, 20 long.
    CHECK_THAT(volume(cube), WithinAbs(8000. - 40., 0.05));
}

TEST_CASE("A fillet removes the corner outside the arc", "[EdgeFillet]")
{
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    const EdgeFillet::SharpEdge edge = corner_edge(EdgeFillet::find_sharp_edges(cube));

    std::string error;
    REQUIRE(apply(cube, {edge}, 2., EdgeFillet::Profile::Fillet, 32, &error));
    INFO(error);
    // Square of side r minus a quarter disc of radius r, 20 long. The arc is a polyline,
    // so slightly more than that is removed.
    const double removed = (4. - PI) * 20.;
    CHECK_THAT(volume(cube), WithinAbs(8000. - removed, 0.1));

    // The rounded edge is gone, no straight edge runs along that corner any more.
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube)) {
        // How far the edge is from running along that corner, at the end that is furthest off.
        const double off_corner = std::max({std::abs(e.a.x() - 20.), std::abs(e.a.y() - 20.), std::abs(e.b.x() - 20.), std::abs(e.b.y() - 20.)});
        CHECK(off_corner >= 1e-3);
    }
}

static indexed_triangle_set make_l_shape();

TEST_CASE("A cove removes a quarter cylinder centred on the edge", "[EdgeFillet]")
{
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    const EdgeFillet::SharpEdge edge = corner_edge(EdgeFillet::find_sharp_edges(cube));
    const double r = 3.;
    CHECK_THAT(EdgeFillet::setback(edge, plain(r, EdgeFillet::Profile::Cove)), WithinAbs(r, 1e-9));

    std::string error;
    const bool ok = apply(cube, {edge}, r, EdgeFillet::Profile::Cove, 64, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(TriangleMesh(cube).stats().open_edges == 0);
    CHECK_THAT(8000. - volume(cube), WithinAbs(PI * r * r / 4. * 20., 0.05));
}

TEST_CASE("A cove on an inside edge adds a quarter round", "[EdgeFillet]")
{
    indexed_triangle_set part = make_l_shape();
    std::vector<EdgeFillet::SharpEdge> inside;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(part))
        if (!e.convex)
            inside.push_back(e);
    REQUIRE(inside.size() == 1);
    const double r = 3.;
    std::string error;
    const bool ok = apply(part, inside, r, EdgeFillet::Profile::Cove, 64, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(TriangleMesh(part).stats().open_edges == 0);
    // The bead stops a little short of both ends of the edge.
    CHECK_THAT(volume(part) - 6000., WithinAbs(PI * r * r / 4. * 20., 0.25));
}

TEST_CASE("A cove on a corner removes an eighth of a ball", "[EdgeFillet]")
{
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    const std::vector<EdgeFillet::Corner> corners = EdgeFillet::find_corners(cube);
    REQUIRE(corners.size() == 8);
    const EdgeFillet::Corner &corner = corners.front();
    const double r = 3.;
    std::string error;

    SECTION("on its own") {
        const bool ok = apply(cube, {}, r, EdgeFillet::Profile::Cove, 32, &error, {corner});
        INFO(error);
        REQUIRE(ok);
        CHECK(TriangleMesh(cube).stats().open_edges == 0);
        CHECK_THAT(8000. - volume(cube), WithinAbs(PI * r * r * r / 6., 0.1));
    }
    SECTION("with its three edges, to which it adds nothing") {
        std::vector<EdgeFillet::SharpEdge> at_corner;
        for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube))
            if ((e.a - corner.p).norm() < 1e-6 || (e.b - corner.p).norm() < 1e-6)
                at_corner.push_back(e);
        REQUIRE(at_corner.size() == 3);
        indexed_triangle_set edges_only = cube;
        REQUIRE(apply(edges_only, at_corner, r, EdgeFillet::Profile::Cove, 32, &error));
        const bool ok = apply(cube, at_corner, r, EdgeFillet::Profile::Cove, 32, &error, {corner});
        INFO(error);
        REQUIRE(ok);
        CHECK(TriangleMesh(cube).stats().open_edges == 0);
        CHECK_THAT(volume(cube), WithinAbs(volume(edges_only), 0.05));
    }
}

TEST_CASE("All four vertical edges of a cube are rounded at once", "[EdgeFillet]")
{
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    std::vector<EdgeFillet::SharpEdge> vertical;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube))
        if (std::abs(std::abs((e.b - e.a).z()) - 20.) < 1e-6)
            vertical.push_back(e);
    REQUIRE(vertical.size() == 4);

    std::string error;
    REQUIRE(apply(cube, vertical, 3., EdgeFillet::Profile::Fillet, 32, &error));
    INFO(error);
    const double removed = 4. * (9. - PI * 9. / 4.) * 20.;
    CHECK_THAT(volume(cube), WithinAbs(8000. - removed, 0.3));
}

// An L of two bars 10 wide, 20 long and 20 high, its inside edge at x = 10, y = 10.
static indexed_triangle_set make_l_shape()
{
    const std::vector<Vec2d> outline{{0., 0.}, {20., 0.}, {20., 10.}, {10., 10.}, {10., 20.}, {0., 20.}, {0., 10.}};
    const int n = int(outline.size());
    indexed_triangle_set its;
    for (const double z : {0., 20.})
        for (const Vec2d &p : outline)
            its.vertices.emplace_back(float(p.x()), float(p.y()), float(z));
    for (int i = 0; i < n; ++i) {
        const int j = (i + 1) % n;
        its.indices.emplace_back(i, j, n + j);
        its.indices.emplace_back(i, n + j, n + i);
    }
    for (const std::array<int, 3> &t : {std::array<int, 3>{0, 1, 2}, {0, 2, 3}, {0, 3, 6}, {6, 3, 4}, {6, 4, 5}}) {
        its.indices.emplace_back(t[0], t[2], t[1]);
        its.indices.emplace_back(n + t[0], n + t[1], n + t[2]);
    }
    return its;
}

TEST_CASE("An inside edge is filled", "[EdgeFillet]")
{
    indexed_triangle_set part = make_l_shape();
    REQUIRE(TriangleMesh(part).stats().open_edges == 0);
    REQUIRE_THAT(volume(part), WithinAbs(6000., 1e-3));
    std::vector<EdgeFillet::SharpEdge> inside;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(part))
        if (!e.convex)
            inside.push_back(e);
    REQUIRE(inside.size() == 1);
    CHECK_THAT(inside.front().length(), WithinAbs(20., 1e-6));
    // The faces on both sides are 10 wide.
    CHECK_THAT(inside.front().max_setback, WithinAbs(10., 1e-3));

    const EdgeFillet::Profile profile = GENERATE(EdgeFillet::Profile::Fillet, EdgeFillet::Profile::Chamfer);
    std::string error;
    const bool ok = apply(part, inside, 2., profile, 32, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(TriangleMesh(part).stats().open_edges == 0);
    // What is between the edge and the new surface, all along it but for a hair at each end.
    const double section = profile == EdgeFillet::Profile::Fillet ? 4. * (1. - PI / 4.) : 2.;
    CHECK_THAT(volume(part) - 6000., WithinAbs(section * 20., 0.05));
    // The edge is gone, and none of the filling sticks out of the two ends.
    for (const stl_vertex &v : part.vertices) {
        CHECK(v.z() > -1e-4f);
        CHECK(v.z() < 20.f + 1e-4f);
    }
}

TEST_CASE("An inside edge and an outside edge are shaped in one go", "[EdgeFillet]")
{
    indexed_triangle_set part = make_l_shape();
    std::vector<EdgeFillet::SharpEdge> both;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(part)) {
        const bool vertical = std::abs(e.a.z() - e.b.z()) > 19.;
        if (vertical && (!e.convex || (std::abs(e.a.x() - 20.) < 1e-6 && std::abs(e.a.y()) < 1e-6)))
            both.push_back(e);
    }
    REQUIRE(both.size() == 2);
    std::string error;
    const bool ok = apply(part, both, 2., EdgeFillet::Profile::Chamfer, 16, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(TriangleMesh(part).stats().open_edges == 0);
    // As much put into the one as taken off the other.
    CHECK_THAT(volume(part), WithinAbs(6000., 0.05));
}

TEST_CASE("A zero area triangle on the edge does not stop the cut", "[EdgeFillet]")
{
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    const EdgeFillet::SharpEdge edge = corner_edge(EdgeFillet::find_sharp_edges(cube));

    // Put a vertex in the middle of the edge the way CAD exports do: one of the two faces
    // is split there, the other keeps the whole edge and a flat triangle fills the gap.
    int va = -1, vb = -1;
    for (int i = 0; i < int(cube.vertices.size()); ++i) {
        if ((cube.vertices[i].cast<double>() - edge.a).norm() < 1e-6) va = i;
        if ((cube.vertices[i].cast<double>() - edge.b).norm() < 1e-6) vb = i;
    }
    REQUIRE(va >= 0);
    REQUIRE(vb >= 0);
    const int vm = int(cube.vertices.size());
    cube.vertices.emplace_back((0.5 * (edge.a + edge.b)).cast<float>());
    bool split = false;
    for (size_t f = 0; f < cube.indices.size() && !split; ++f)
        for (int i = 0; i < 3 && !split; ++i) {
            const int from = cube.indices[f][i], to = cube.indices[f][(i + 1) % 3], opp = cube.indices[f][(i + 2) % 3];
            if (from == va && to == vb) {
                cube.indices[f] = stl_triangle_vertex_indices(va, vm, opp);
                cube.indices.emplace_back(vm, vb, opp);
                cube.indices.emplace_back(va, vb, vm);
                split = true;
            }
        }
    REQUIRE(split);

    // The edge is still offered as one piece.
    const std::vector<EdgeFillet::SharpEdge> edges = EdgeFillet::find_sharp_edges(cube);
    CHECK(edges.size() == 12);

    std::string error;
    REQUIRE(apply(cube, {corner_edge(edges)}, 2., EdgeFillet::Profile::Chamfer, 16, &error));
    INFO(error);
    CHECK_THAT(volume(cube), WithinAbs(8000. - 40., 0.05));
}

TEST_CASE("The four edges around one face are cut together", "[EdgeFillet]")
{
    const double radius = GENERATE(0.75, 3.);
    const auto profile = GENERATE(EdgeFillet::Profile::Fillet, EdgeFillet::Profile::Chamfer);
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    std::vector<EdgeFillet::SharpEdge> top;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube))
        if (std::abs(e.a.z() - 20.) < 1e-6 && std::abs(e.b.z() - 20.) < 1e-6)
            top.push_back(e);
    REQUIRE(top.size() == 4);

    std::string error;
    const bool ok = apply(cube, top, radius, profile, 24, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(volume(cube) < 8000.);
    CHECK(volume(cube) > 8000. - 4. * radius * radius * 20.);
}

TEST_CASE("Rounding all twelve edges of a cube gives round corners", "[EdgeFillet]")
{
    const double r = GENERATE(0.75, 3.);
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    const std::vector<EdgeFillet::SharpEdge> edges = EdgeFillet::find_sharp_edges(cube);
    REQUIRE(edges.size() == 12);

    std::string error;
    const bool ok = apply(cube, edges, r, EdgeFillet::Profile::Fillet, 24, &error);
    INFO(error);
    REQUIRE(ok);
    // A cube with every edge and corner rounded: the core, six slabs, twelve quarter
    // cylinders and eight eighths of a ball.
    const double c = 20. - 2. * r;
    const double expected = c * c * c + 6. * c * c * r + 12. * (PI * r * r / 4.) * c + (4. / 3.) * PI * r * r * r;
    // The arcs are made of straight pieces, so a little more than that goes.
    CHECK_THAT(volume(cube), WithinAbs(expected, 0.01 * r * r * 20.));
    CHECK(volume(cube) < expected);
    CHECK(TriangleMesh(cube).stats().open_edges == 0);
}

TEST_CASE("An edge next to one rounded before is rounded", "[EdgeFillet]")
{
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    std::string error;
    REQUIRE(apply(cube, {corner_edge(EdgeFillet::find_sharp_edges(cube))}, 2., EdgeFillet::Profile::Fillet, 24, &error));
    const double after_first = volume(cube);

    // The two top edges that ran into the rounded one are now one edge that follows the fillet
    // from one to the other: 18 straight, a quarter circle of radius 2, 18 straight.
    std::vector<EdgeFillet::SharpEdge> next;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube))
        if (e.curved() && !e.closed && std::all_of(e.path.begin(), e.path.end(), [](const Vec3d &p) { return std::abs(p.z() - 20.) < 1e-4; }))
            next.push_back(e);
    REQUIRE(next.size() == 1);
    CHECK_THAT(next.front().length(), WithinAbs(36. + PI, 0.01));

    // Smaller than the fillet it goes around, or the cut would fold up on the inside of the bend.
    const bool ok = apply(cube, next, 1., EdgeFillet::Profile::Fillet, 24, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(volume(cube) < after_first);
    CHECK(TriangleMesh(cube).stats().open_edges == 0);
}

TEST_CASE("A size too large for a bend goes straight through it", "[EdgeFillet]")
{
    // Round one edge of a cube with radius 2, then ask for 3 along the edge that now runs
    // around the fillet. The cut cannot follow that bend, so the two straight stretches are cut
    // on their own, each carrying on to where the cube's corner used to be.
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    std::string error;
    REQUIRE(apply(cube, {corner_edge(EdgeFillet::find_sharp_edges(cube))}, 2., EdgeFillet::Profile::Fillet, 24, &error));

    std::vector<EdgeFillet::SharpEdge> around;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube))
        if (e.curved() && !e.closed && std::all_of(e.path.begin(), e.path.end(), [](const Vec3d &p) { return std::abs(p.z() - 20.) < 1e-4; }))
            around.push_back(e);
    REQUIRE(around.size() == 1);

    CHECK(make_cutters(around.front(), 3., EdgeFillet::Profile::Chamfer, 24).size() == 2);
    // A size the bend has room for is swept around it in one piece.
    CHECK(make_cutters(around.front(), 1., EdgeFillet::Profile::Chamfer, 24).size() == 1);

    const double before = volume(cube);
    const bool ok = apply(cube, around, 3., EdgeFillet::Profile::Chamfer, 24, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(TriangleMesh(cube).stats().open_edges == 0);
    // At least the two chamfers along the 18 mm of straight edge each.
    CHECK(before - volume(cube) > 2. * 18. * 4.5 - 1.);
}

TEST_CASE("A loop is cut alike on both sides of every bend left out", "[EdgeFillet]")
{
    // Round the four vertical edges of a cube with radius 1: the outline of the top is now one
    // loop with four bends, all too tight for a chamfer of 2. The four straight stretches are
    // cut on their own and are all alike, also the two next to the bend the loop is opened in.
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    std::vector<EdgeFillet::SharpEdge> vertical;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube))
        if (std::abs(e.a.z() - e.b.z()) > 19.)
            vertical.push_back(e);
    REQUIRE(vertical.size() == 4);
    std::string error;
    REQUIRE(apply(cube, vertical, 1., EdgeFillet::Profile::Fillet, 24, &error));

    std::vector<EdgeFillet::SharpEdge> outline;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube))
        if (e.closed && std::all_of(e.path.begin(), e.path.end(), [](const Vec3d &p) { return std::abs(p.z() - 20.) < 1e-4; }))
            outline.push_back(e);
    REQUIRE(outline.size() == 1);

    const std::vector<indexed_triangle_set> cutters = make_cutters(outline.front(), 2., EdgeFillet::Profile::Chamfer, 24);
    REQUIRE(cutters.size() == 4);
    for (const indexed_triangle_set &cutter : cutters)
        CHECK_THAT(volume(cutter), WithinAbs(volume(cutters.front()), 0.05));

    // A size at which the vertices at both ends of a straight side are too tight as well: the
    // side between them is still what is cut.
    const std::vector<indexed_triangle_set> wide = make_cutters(outline.front(), 3., EdgeFillet::Profile::Chamfer, 24);
    REQUIRE(wide.size() == 4);
    for (const indexed_triangle_set &cutter : wide)
        CHECK_THAT(volume(cutter), WithinAbs(volume(wide.front()), 0.05));
    const double before = volume(cube);
    const bool ok = apply(cube, outline, 3., EdgeFillet::Profile::Chamfer, 24, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(TriangleMesh(cube).stats().open_edges == 0);
    // Four chamfers along 18 mm of straight side each, less where two of them cross near a corner.
    CHECK(before - volume(cube) > 300.);
    CHECK(before - volume(cube) < 4. * 18. * 4.5);
}

// The cube of 20 mm with its vertical edge at x = 20, y = 20 shaped as given. Returns what went.
static double cut_corner_edge(const EdgeFillet::EdgeShape &shape, int segments = 32)
{
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    std::string error;
    const bool ok = EdgeFillet::apply(cube, {{corner_edge(EdgeFillet::find_sharp_edges(cube)), shape}}, {}, segments, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(TriangleMesh(cube).stats().open_edges == 0);
    return 8000. - volume(cube);
}

TEST_CASE("A chamfer reaches a different distance along each face", "[EdgeFillet]")
{
    EdgeFillet::EdgeShape shape = plain(2., EdgeFillet::Profile::Chamfer);
    shape.size2 = 4.;
    CHECK_THAT(cut_corner_edge(shape), WithinAbs(0.5 * 2. * 4. * 20., 1e-2));
}

TEST_CASE("The two edges a chamfer makes are rounded", "[EdgeFillet]")
{
    EdgeFillet::EdgeShape shape = plain(4., EdgeFillet::Profile::Chamfer);
    shape.smoothing = 1.;
    // Each of the two corners of 135 degrees loses what is outside an arc of radius 1 in it.
    const double sliver = std::tan(PI / 8.) - PI / 8.;
    // The arcs are made of chords, which take a little more than the arcs would.
    CHECK_THAT(cut_corner_edge(shape), WithinAbs((0.5 * 4. * 4. + 2. * sliver) * 20., 0.05));
    CHECK_THAT(EdgeFillet::setback(corner_edge(EdgeFillet::find_sharp_edges(its_make_cube(20., 20., 20.))), shape), WithinAbs(4. + std::tan(PI / 8.), 1e-6));

    // More smoothing than there is room for still leaves a sound cut.
    shape.smoothing = 50.;
    const double removed = cut_corner_edge(shape);
    CHECK(removed > 0.5 * 4. * 4. * 20.);
    CHECK(removed < 4. * 4. * 20.);
}

TEST_CASE("A cut is limited to a part of the edge", "[EdgeFillet]")
{
    EdgeFillet::EdgeShape shape = plain(2., EdgeFillet::Profile::Chamfer);
    shape.inset_start = 5.;
    shape.inset_end   = 3.;
    // Square ends: the section along the 12 mm that are left.
    CHECK_THAT(cut_corner_edge(shape), WithinAbs(2. * 12., 1e-2));

    // Nothing left to cut.
    shape.inset_end = 15.;
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    CHECK(EdgeFillet::make_cutters(corner_edge(EdgeFillet::find_sharp_edges(cube)), shape).empty());
}

TEST_CASE("A cut grows from nothing along a transition", "[EdgeFillet]")
{
    EdgeFillet::EdgeShape shape = plain(2., EdgeFillet::Profile::Chamfer);

    SECTION("evenly over the whole edge") {
        shape.transition_start = 20.;
        shape.easing           = EdgeFillet::Easing::Linear;
        // The section is half the size squared, the size 2 s / 20.
        CHECK_THAT(cut_corner_edge(shape), WithinAbs(0.5 * 4. * 20. / 3., 0.1));
    }
    SECTION("smoothly at both ends of a part of the edge") {
        shape.inset_start      = 3.;
        shape.inset_end        = 3.;
        shape.transition_start = 5.;
        shape.transition_end   = 5.;
        // 4 mm at full size, and twice 5 mm along which the size is 2 (3 u^2 - 2 u^3).
        const double eased = 9. / 5. - 2. + 4. / 7.;
        CHECK_THAT(cut_corner_edge(shape), WithinAbs(2. * 4. + 2. * 2. * 5. * eased, 0.1));
    }
    SECTION("with a round end") {
        shape.inset_start      = 3.;
        shape.transition_start = 2.;
        shape.easing           = EdgeFillet::Easing::Round;
        // 15 mm at full size, and 2 mm along which the size is 2 sqrt(1 - (1 - u)^2).
        CHECK_THAT(cut_corner_edge(shape), WithinAbs(2. * 15. + 2. * 2. * (2. / 3.), 0.1));
    }
    SECTION("a fillet is cut the same way") {
        shape.profile          = EdgeFillet::Profile::Fillet;
        shape.transition_start = 6.;
        shape.transition_end   = 6.;
        const double removed = cut_corner_edge(shape);
        CHECK(removed > 4. * (1. - PI / 4.) * 8.);
        CHECK(removed < 4. * (1. - PI / 4.) * 20.);
    }
}

TEST_CASE("The size changes from one end of the edge to the other", "[EdgeFillet]")
{
    EdgeFillet::EdgeShape shape = plain(1., EdgeFillet::Profile::Chamfer);
    shape.end_size = 3.;
    // Half the square of a size that goes from 1 to 3.
    const double removed = cut_corner_edge(shape);
    CHECK_THAT(removed, WithinAbs(0.5 * 20. * (1. + 2. + 4. / 3.), 0.1));
}

TEST_CASE("A fillet on a bottom edge is kept printable", "[EdgeFillet]")
{
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    std::vector<EdgeFillet::EdgeCut> bottom;
    EdgeFillet::EdgeShape shape = plain(4., EdgeFillet::Profile::Fillet);
    shape.max_overhang_deg = 45.;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube))
        if (std::abs(e.a.z()) < 1e-6 && std::abs(e.b.z()) < 1e-6 && std::abs(e.a.y()) < 1e-6 && std::abs(e.b.y()) < 1e-6)
            bottom.push_back({e, shape});
    REQUIRE(bottom.size() == 1);
    std::string error;
    const bool ok = EdgeFillet::apply(cube, bottom, {}, 32, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(TriangleMesh(cube).stats().open_edges == 0);

    // Nothing but the bottom itself hangs over by more than 45 degrees.
    for (const stl_triangle_vertex_indices &f : cube.indices) {
        const Vec3d a = cube.vertices[f[0]].cast<double>(), b = cube.vertices[f[1]].cast<double>(), c = cube.vertices[f[2]].cast<double>();
        if (std::max({a.z(), b.z(), c.z()}) < 1e-4)
            continue;
        const Vec3d n = (b - a).cross(c - a);
        if (n.norm() < 1e-9)
            continue;
        CHECK(-n.normalized().z() < std::sin(PI / 4.) + 1e-3);
    }
    // The arc down to where it is at 45 degrees, from there straight to the bottom.
    const double section = 16. * ((1. - PI / 4.) - (std::tan(PI / 8.) - PI / 8.));
    CHECK_THAT(8000. - volume(cube), WithinAbs(section * 20., 0.05));
}

TEST_CASE("A corner cut is limited by the shortest edge, however short", "[EdgeFillet]")
{
    // The vertical edges of a thin plate are too short to be offered as edges, but they are
    // what a cut at its corners cannot reach past.
    const indexed_triangle_set plate = its_make_cube(20., 20., 0.4);
    const std::vector<EdgeFillet::Corner> corners = EdgeFillet::find_corners(plate);
    REQUIRE(corners.size() == 8);
    for (const EdgeFillet::Corner &c : corners)
        CHECK_THAT(c.max_reach, WithinAbs(0.4, 1e-6));
    CHECK_FALSE(check({}, {corners.front()}, 2., EdgeFillet::Profile::Chamfer));
    CHECK(check({}, {corners.front()}, 0.3, EdgeFillet::Profile::Chamfer));
}

TEST_CASE("A fillet follows an earlier fillet of the same radius", "[EdgeFillet]")
{
    // The usual way to work: round a vertical edge, then the top edge that now runs around it,
    // with the same radius. On the inside of the bend the cut pinches to a point and the corner
    // comes out as a piece of a sphere.
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    std::string error;
    REQUIRE(apply(cube, {corner_edge(EdgeFillet::find_sharp_edges(cube))}, 2., EdgeFillet::Profile::Fillet, 24, &error));
    const double after_first = volume(cube);

    std::vector<EdgeFillet::SharpEdge> around;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube))
        if (e.curved() && !e.closed && std::all_of(e.path.begin(), e.path.end(), [](const Vec3d &p) { return std::abs(p.z() - 20.) < 1e-4; }))
            around.push_back(e);
    REQUIRE(around.size() == 1);

    const bool ok = apply(cube, around, 2., EdgeFillet::Profile::Fillet, 24, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(TriangleMesh(cube).stats().open_edges == 0);
    // Two straight runs of 18 and, around the bend, the same section turned a quarter of the
    // way around the centre of the bend, which its inner side sits on.
    const double r = 2.;
    const double area = r * r * (1. - PI / 4.);
    const double centroid = r * (5. / 6. - PI / 4.) / (1. - PI / 4.); // from the edge inwards
    const double removed = 36. * area + (PI / 2.) * (r - centroid) * area;
    CHECK_THAT(after_first - volume(cube), WithinAbs(removed, 0.15));
}

TEST_CASE("A cube has eight corners", "[EdgeFillet]")
{
    const indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    const std::vector<EdgeFillet::Corner> corners = EdgeFillet::find_corners(cube);
    REQUIRE(corners.size() == 8);
    for (const EdgeFillet::Corner &c : corners)
        CHECK_THAT(c.max_reach, WithinAbs(20., 1e-6));

    // A cylinder has none: its rims do not meet anything.
    const indexed_triangle_set cylinder = its_make_cylinder(10., 20.);
    CHECK(EdgeFillet::find_corners(cylinder).empty());
}

TEST_CASE("The tip of a corner is cut off", "[EdgeFillet]")
{
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    const std::vector<EdgeFillet::SharpEdge> edges = EdgeFillet::find_sharp_edges(cube);
    std::vector<EdgeFillet::Corner> corners = EdgeFillet::find_corners(cube);
    REQUIRE(corners.size() == 8);
    const double s = 3.;
    std::string error;

    SECTION("chamfer: a flat cut, one corner of the cube with legs s goes") {
        const bool ok = apply(cube, {}, s, EdgeFillet::Profile::Chamfer, 16, &error, {corners.front()});
        INFO(error);
        REQUIRE(ok);
        CHECK_THAT(8000. - volume(cube), WithinAbs(s * s * s / 6., 1e-3));
        CHECK(TriangleMesh(cube).stats().open_edges == 0);
        // The three edges are still there, shorter by s, and three new ones bound the cut.
        int shortened = 0;
        for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube))
            if (std::abs(e.length() - (20. - s)) < 1e-3)
                ++shortened;
        CHECK(shortened == 3);
    }
    SECTION("fillet: a dome, less goes than with the flat cut") {
        const bool ok = apply(cube, {}, s, EdgeFillet::Profile::Fillet, 16, &error, {corners.front()});
        INFO(error);
        REQUIRE(ok);
        const double removed = 8000. - volume(cube);
        CHECK(removed > 0.);
        CHECK(removed < s * s * s / 6.);
        CHECK(TriangleMesh(cube).stats().open_edges == 0);
        // Nothing beyond the reach of the cut is touched. (The cutter is a hair wider than the
        // corner, which lets it graze the edges a fraction of a millimetre past that point.)
        const Vec3d &p = corners.front().p;
        for (const stl_vertex &v : cube.vertices) {
            const Vec3d d = (v.cast<double>() - p).cwiseAbs();
            // A vertex still on one of the faces of the cube has not been moved off it.
            const bool on_cube_face = (d.array() < 1e-4 || d.array() > 20. - 1e-4).any();
            if (!on_cube_face) {
                INFO("vertex " << v.transpose());
                CHECK(d.maxCoeff() <= s + 0.2);
            }
        }
    }
    SECTION("all eight at once, and together with an edge") {
        const bool ok = apply(cube, {corner_edge(edges)}, 2., EdgeFillet::Profile::Fillet, 16, &error, corners);
        INFO(error);
        REQUIRE(ok);
        CHECK(volume(cube) < 8000.);
        CHECK(TriangleMesh(cube).stats().open_edges == 0);
    }
}

TEST_CASE("A cut leaves a part the next cut accepts", "[EdgeFillet]")
{
    // The end of a rounded edge used to be left with vertices a few millionths of a millimetre
    // apart and triangles of no width folded between them.
    const double r1 = GENERATE(0.75, 1., 2.);
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    std::vector<EdgeFillet::SharpEdge> first;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube))
        if (std::abs(e.a.x()) < 1e-6 && std::abs(e.b.x()) < 1e-6 && std::abs(e.a.z() - 20.) < 1e-6 && std::abs(e.b.z() - 20.) < 1e-6)
            first.push_back(e);
    REQUIRE(first.size() == 1);
    std::string error;
    REQUIRE(apply(cube, first, r1, EdgeFillet::Profile::Fillet, 24, &error));

    for (size_t i = 0; i < cube.vertices.size(); ++i)
        for (size_t j = i + 1; j < cube.vertices.size(); ++j)
            REQUIRE((cube.vertices[i] - cube.vertices[j]).norm() > 1e-5f);
    for (const stl_triangle_vertex_indices &f : cube.indices) {
        const Vec3d a = cube.vertices[f[0]].cast<double>(), b = cube.vertices[f[1]].cast<double>(), c = cube.vertices[f[2]].cast<double>();
        const double longest = std::max({(b - a).norm(), (c - b).norm(), (a - c).norm()});
        REQUIRE((b - a).cross(c - a).norm() / longest > 1e-6);
    }

    // The three edges at the next corner along, with a larger radius than the first fillet.
    // One of them now runs on around the end of that fillet, a bend far too tight for this cut:
    // the cut carries on straight through it instead.
    std::vector<EdgeFillet::SharpEdge> three;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cube)) {
        const std::vector<Vec3d> pts = e.polyline();
        if ((pts.front() - Vec3d(20., 0., 20.)).norm() < 1e-4 || (pts.back() - Vec3d(20., 0., 20.)).norm() < 1e-4)
            three.push_back(e);
    }
    REQUIRE(three.size() == 3);
    CHECK(check(three, {}, 3., EdgeFillet::Profile::Fillet, 24, &error));
    const double before = volume(cube);
    const bool ok = apply(cube, three, 3., EdgeFillet::Profile::Fillet, 24, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(volume(cube) < before);
    CHECK(TriangleMesh(cube).stats().open_edges == 0);
}

TEST_CASE("A cut leaves the other shells of the part as they are", "[EdgeFillet]")
{
    // Three boxes in one mesh. The second and third face each other across the smallest gap a
    // float can hold there, far less than the distance within which the vertices of a cut are welded.
    indexed_triangle_set mesh = its_make_cube(20., 20., 20.);
    const float gap_start = 40.f, gap_end = std::nextafter(40.f, 50.f);
    for (const auto &[from, to] : {std::pair<float, float>{30.f, gap_start}, std::pair<float, float>{gap_end, 50.f}}) {
        indexed_triangle_set box = its_make_cube(1., 20., 20.);
        for (stl_vertex &v : box.vertices)
            v.x() = v.x() < 0.5f ? from : to;
        its_merge(mesh, box);
    }

    std::vector<EdgeFillet::SharpEdge> edge;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(mesh))
        if (std::abs(e.a.x()) < 1e-6 && std::abs(e.b.x()) < 1e-6 && std::abs(e.a.z() - 20.) < 1e-6 && std::abs(e.b.z() - 20.) < 1e-6)
            edge.push_back(e);
    REQUIRE(edge.size() == 1);
    std::string error;
    const bool ok = apply(mesh, edge, 2., EdgeFillet::Profile::Chamfer, 16, &error);
    INFO(error);
    REQUIRE(ok);

    // Every edge has two faces, the ones along the gap too.
    std::map<std::pair<int, int>, int> faces_at;
    for (const stl_triangle_vertex_indices &f : mesh.indices)
        for (int i = 0; i < 3; ++i)
            ++faces_at[std::minmax(f[i], f[(i + 1) % 3])];
    CHECK(std::all_of(faces_at.begin(), faces_at.end(), [](const auto &e) { return e.second == 2; }));
    CHECK_THAT(volume(mesh), WithinAbs(8000. - 2. * 2. / 2. * 20. + 2. * 10. * 400., 1e-2));
}

TEST_CASE("The tip of a cone is cut off", "[EdgeFillet]")
{
    indexed_triangle_set cone = its_make_cone(10., 20.);
    const std::vector<EdgeFillet::SharpEdge> edges = EdgeFillet::find_sharp_edges(cone);
    const std::vector<EdgeFillet::Corner> tips = EdgeFillet::find_corners(cone);
    // The apex and nothing else: not the rim, not the middle of the base.
    REQUIRE(tips.size() == 1);
    const EdgeFillet::Corner &tip = tips.front();
    CHECK(tip.pointed);
    CHECK_THAT(tip.p.z(), WithinAbs(20., 1e-6));
    CHECK_THAT(tip.axis.z(), WithinAbs(-1., 1e-3));
    const double slant = std::sqrt(10. * 10. + 20. * 20.);
    CHECK_THAT(tip.cos_opening, WithinAbs(20. / slant, 1e-3));
    CHECK_THAT(tip.max_reach, WithinAbs(slant, 1e-3));

    const double s = 5.;
    const double cos_a = 20. / slant, sin_a = 10. / slant;
    // The small cone with a side of s.
    const double small_cone = PI * (s * sin_a) * (s * sin_a) * (s * cos_a) / 3.;
    const double before = volume(cone);
    std::string error;

    SECTION("chamfer cuts the small cone off") {
        const bool ok = apply(cone, {}, s, EdgeFillet::Profile::Chamfer, 16, &error, tips);
        INFO(error);
        REQUIRE(ok);
        CHECK_THAT(before - volume(cone), WithinAbs(small_cone, 0.1));
        CHECK(TriangleMesh(cone).stats().open_edges == 0);
        // The cut leaves a round edge that can be worked on in turn, and no tip.
        CHECK(EdgeFillet::find_corners(cone).empty());
    }
    SECTION("fillet leaves a ball in the tip") {
        const bool ok = apply(cone, {}, s, EdgeFillet::Profile::Fillet, 16, &error, tips);
        INFO(error);
        REQUIRE(ok);
        // The small cone less the part of the ball above the circle where it touches.
        const double rho = s * sin_a / cos_a;
        const double cap = rho - (s / cos_a - s * cos_a);
        const double ball_part = PI * cap * cap * (3. * rho - cap) / 3.;
        CHECK_THAT(before - volume(cone), WithinAbs(small_cone - ball_part, 0.15));
        CHECK(TriangleMesh(cone).stats().open_edges == 0);
        // Smooth now: neither a tip nor a new sharp edge where the ball meets the side.
        CHECK(EdgeFillet::find_corners(cone).empty());
        CHECK(EdgeFillet::find_sharp_edges(cone).size() == edges.size());
    }
}

TEST_CASE("Shapes without a pointed tip get none", "[EdgeFillet]")
{
    // A cube has its eight corners and no pointed tips, a cylinder and a sphere have neither.
    const indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    for (const EdgeFillet::Corner &c : EdgeFillet::find_corners(cube))
        CHECK_FALSE(c.pointed);
    const indexed_triangle_set cylinder = its_make_cylinder(10., 20.);
    CHECK(EdgeFillet::find_corners(cylinder).empty());
    const indexed_triangle_set sphere = its_make_sphere(10., PI / 18.);
    CHECK(EdgeFillet::find_corners(sphere).empty());
    // A pyramid has its apex, the four corners of its base are ordinary corners.
    // (Not its_make_pyramid(): the faces of that one are not all wound the same way.)
    indexed_triangle_set pyramid;
    pyramid.vertices = {{-10.f, -10.f, 0.f}, {10.f, -10.f, 0.f}, {10.f, 10.f, 0.f}, {-10.f, 10.f, 0.f}, {0.f, 0.f, 15.f}};
    pyramid.indices  = {{0, 2, 1}, {0, 3, 2}, {0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}};
    int pointed = 0, plain = 0;
    for (const EdgeFillet::Corner &c : EdgeFillet::find_corners(pyramid))
        ++(c.pointed ? pointed : plain);
    CHECK(pointed == 1);
    CHECK(plain == 4);
}

// A cube with the edge corner_edge() gives shaped, and that edge as it was.
static indexed_triangle_set shaped_cube(const EdgeFillet::EdgeShape &shape, EdgeFillet::SharpEdge &edge)
{
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    edge = corner_edge(EdgeFillet::find_sharp_edges(cube));
    std::string error;
    const bool ok = EdgeFillet::apply(cube, {{edge, shape}}, {}, 16, &error);
    INFO(error);
    REQUIRE(ok);
    return cube;
}

TEST_CASE("An edge shaped before is found again", "[EdgeFillet]")
{
    const EdgeFillet::Profile profile = GENERATE(EdgeFillet::Profile::Fillet, EdgeFillet::Profile::Chamfer, EdgeFillet::Profile::Cove);
    const double size = GENERATE(1., 2., 3.);
    CAPTURE(int(profile), size);
    EdgeFillet::SharpEdge was;
    indexed_triangle_set cube = shaped_cube(plain(size, profile), was);
    const double shaped_volume = volume(cube);

    const std::vector<EdgeFillet::Blend> blends = EdgeFillet::find_blends(cube);
    REQUIRE(blends.size() == 1);
    const EdgeFillet::Blend &blend = blends.front();
    CHECK(blend.profile == profile);
    CHECK_THAT(blend.size, WithinAbs(size, 0.01));
    CHECK(blend.size2 == 0.);
    CHECK(blend.edge.convex);
    CHECK_THAT(blend.edge.angle, WithinAbs(PI / 2., 1e-4));
    // The edge that was there, from end to end.
    const bool same_way = (blend.edge.a - was.a).norm() < (blend.edge.a - was.b).norm();
    CHECK((blend.edge.a - (same_way ? was.a : was.b)).norm() < 1e-3);
    CHECK((blend.edge.b - (same_way ? was.b : was.a)).norm() < 1e-3);
    REQUIRE(blend.restorable());

    std::string error;
    SECTION("and made sharp") {
        const bool ok = EdgeFillet::restore_edges(cube, blends, &error);
        INFO(error);
        REQUIRE(ok);
        CHECK(TriangleMesh(cube).stats().open_edges == 0);
        CHECK_THAT(volume(cube), WithinAbs(8000., 1e-2));
        CHECK(EdgeFillet::find_sharp_edges(cube).size() == 12);
        CHECK(EdgeFillet::find_blends(cube).empty());
    }
    SECTION("and given another shape, as if the cube had been cut that way") {
        const EdgeFillet::Profile to_profile = GENERATE(EdgeFillet::Profile::Fillet, EdgeFillet::Profile::Chamfer);
        const double to_size = GENERATE(1.5, 4.);
        CAPTURE(int(to_profile), to_size);
        EdgeFillet::SharpEdge unused;
        const double expected = volume(shaped_cube(plain(to_size, to_profile), unused));
        const bool ok = EdgeFillet::apply(cube, {}, {}, {{blend, plain(to_size, to_profile), false}}, 16, &error);
        INFO(error);
        REQUIRE(ok);
        CHECK(TriangleMesh(cube).stats().open_edges == 0);
        CHECK_THAT(volume(cube), WithinAbs(expected, 0.02));
    }
    SECTION("and only made sharp by apply") {
        const bool ok = EdgeFillet::apply(cube, {}, {}, {{blend, plain(1., profile), true}}, 16, &error);
        INFO(error);
        REQUIRE(ok);
        CHECK(volume(cube) > shaped_volume);
        CHECK_THAT(volume(cube), WithinAbs(8000., 1e-2));
    }
}

TEST_CASE("An inside edge filled before is found and can be changed", "[EdgeFillet]")
{
    auto filled = [](double size) {
        indexed_triangle_set part = make_l_shape();
        std::vector<EdgeFillet::SharpEdge> inside;
        for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(part))
            if (!e.convex)
                inside.push_back(e);
        REQUIRE(inside.size() == 1);
        REQUIRE(apply(part, inside, size, EdgeFillet::Profile::Fillet));
        return part;
    };
    indexed_triangle_set part = filled(2.);
    const std::vector<EdgeFillet::Blend> blends = EdgeFillet::find_blends(part);
    REQUIRE(blends.size() == 1);
    const EdgeFillet::Blend &blend = blends.front();
    CHECK(blend.profile == EdgeFillet::Profile::Fillet);
    CHECK_THAT(blend.size, WithinAbs(2., 0.01));
    CHECK_FALSE(blend.edge.convex);
    CHECK_THAT(blend.edge.length(), WithinAbs(20., 0.05));
    REQUIRE(blend.restorable());

    std::string error;
    SECTION("sharp") {
        const bool ok = EdgeFillet::restore_edges(part, blends, &error);
        INFO(error);
        REQUIRE(ok);
        CHECK(TriangleMesh(part).stats().open_edges == 0);
        CHECK_THAT(volume(part), WithinAbs(6000., 1e-2));
        CHECK(EdgeFillet::find_blends(part).empty());
        std::vector<EdgeFillet::SharpEdge> inside;
        for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(part))
            if (!e.convex)
                inside.push_back(e);
        REQUIRE(inside.size() == 1);
        CHECK_THAT(inside.front().length(), WithinAbs(20., 1e-3));
    }
    SECTION("larger") {
        const bool ok = EdgeFillet::apply(part, {}, {}, {{blend, plain(4., EdgeFillet::Profile::Fillet), false}}, 16, &error);
        INFO(error);
        REQUIRE(ok);
        CHECK(TriangleMesh(part).stats().open_edges == 0);
        // The strip ends a little short of the ends of the edge, and what is added to it does so again.
        CHECK_THAT(volume(part), WithinAbs(volume(filled(4.)), 0.15));
    }
    SECTION("smaller") {
        const bool ok = EdgeFillet::apply(part, {}, {}, {{blend, plain(1., EdgeFillet::Profile::Fillet), false}}, 16, &error);
        INFO(error);
        REQUIRE(ok);
        CHECK(TriangleMesh(part).stats().open_edges == 0);
        CHECK_THAT(volume(part), WithinAbs(volume(filled(1.)), 0.05));
    }
    SECTION("another profile") {
        const bool ok = EdgeFillet::apply(part, {}, {}, {{blend, plain(2., EdgeFillet::Profile::Chamfer), false}}, 16, &error);
        INFO(error);
        REQUIRE(ok);
        CHECK(TriangleMesh(part).stats().open_edges == 0);
        CHECK_THAT(volume(part) - 6000., WithinAbs(2. * 20., 0.2));
    }
}

TEST_CASE("An inside fillet that ends in a face is made sharp", "[EdgeFillet]")
{
    // An L with its inside corner at (10, 10) rounded by 2 mm, the way a CAD program leaves it:
    // the fillet runs the whole height and ends in the top and the bottom.
    const double r = 2.;
    const int    steps = 16;
    std::vector<Vec2d> outline{{0., 0.}, {20., 0.}, {20., 10.}};
    for (int i = 0; i <= steps; ++i) {
        const double a = -0.5 * PI - 0.5 * PI * i / steps;
        outline.emplace_back(10. + r + r * std::cos(a), 10. + r + r * std::sin(a));
    }
    outline.emplace_back(10., 20.);
    outline.emplace_back(0., 20.);
    const int n = int(outline.size());
    indexed_triangle_set part;
    for (const double z : {0., 20.})
        for (const Vec2d &p : outline)
            part.vertices.emplace_back(float(p.x()), float(p.y()), float(z));
    for (int i = 0; i < n; ++i) {
        const int j = (i + 1) % n;
        part.indices.emplace_back(i, j, n + j);
        part.indices.emplace_back(i, n + j, n + i);
    }
    // Every point of the outline is seen from the first one.
    for (int i = 1; i + 1 < n; ++i) {
        part.indices.emplace_back(0, i + 1, i);
        part.indices.emplace_back(n, n + i, n + i + 1);
    }
    REQUIRE(TriangleMesh(part).stats().open_edges == 0);
    const double rounded = 20. * (300. + r * r * (1. - PI / 4.));
    // The arc is made of flats, which leave a little more in the corner.
    REQUIRE_THAT(volume(part), WithinAbs(rounded, 0.15));

    const std::vector<EdgeFillet::Blend> blends = EdgeFillet::find_blends(part);
    REQUIRE(blends.size() == 1);
    const EdgeFillet::Blend &blend = blends.front();
    CHECK_FALSE(blend.edge.convex);
    CHECK_THAT(blend.size, WithinAbs(r, 0.01));
    CHECK_THAT(blend.edge.length(), WithinAbs(20., 1e-3));
    REQUIRE(blend.restorable());

    std::string error;
    const bool ok = EdgeFillet::restore_edges(part, blends, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(TriangleMesh(part).stats().open_edges == 0);
    CHECK_THAT(volume(part), WithinAbs(6000., 1e-2));
    CHECK(EdgeFillet::find_blends(part).empty());
    // The top and the bottom lost the corner, the two walls go down to the edge.
    std::vector<EdgeFillet::SharpEdge> inside;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(part))
        if (!e.convex)
            inside.push_back(e);
    REQUIRE(inside.size() == 1);
    CHECK_THAT(inside.front().length(), WithinAbs(20., 1e-3));
    CHECK_THAT((inside.front().a - Vec3d(10., 10., inside.front().a.z())).norm(), WithinAbs(0., 1e-3));
}

TEST_CASE("The fillets on both sides of a wall are made sharp together", "[EdgeFillet]")
{
    // A wall 4 mm thick standing in the middle of a base 5 mm high, both 20 mm long.
    const std::vector<Vec2d> outline{{0., 0.}, {20., 0.}, {20., 5.}, {12., 5.}, {12., 20.}, {8., 20.}, {8., 5.}, {0., 5.}};
    const int n = int(outline.size());
    indexed_triangle_set part;
    for (const double z : {0., 20.})
        for (const Vec2d &p : outline)
            part.vertices.emplace_back(float(p.x()), float(p.y()), float(z));
    for (int i = 0; i < n; ++i) {
        const int j = (i + 1) % n;
        part.indices.emplace_back(i, j, n + j);
        part.indices.emplace_back(i, n + j, n + i);
    }
    for (const std::array<int, 3> &t : {std::array<int, 3>{0, 1, 2}, {0, 2, 3}, {0, 3, 6}, {0, 6, 7}, {6, 3, 4}, {6, 4, 5}}) {
        part.indices.emplace_back(t[0], t[2], t[1]);
        part.indices.emplace_back(n + t[0], n + t[1], n + t[2]);
    }
    REQUIRE(TriangleMesh(part).stats().open_edges == 0);
    REQUIRE_THAT(volume(part), WithinAbs(3200., 1e-3));
    std::vector<EdgeFillet::SharpEdge> inside;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(part))
        if (!e.convex)
            inside.push_back(e);
    REQUIRE(inside.size() == 2);
    std::string error;
    REQUIRE(apply(part, inside, 2., EdgeFillet::Profile::Fillet, 16, &error));
    CHECK(volume(part) > 3210.);

    const std::vector<EdgeFillet::Blend> blends = EdgeFillet::find_blends(part);
    REQUIRE(blends.size() == 2);
    CHECK(blends[0].restorable());
    CHECK(blends[1].restorable());
    const bool ok = EdgeFillet::apply(part, {}, {}, {{blends[0], {}, true}, {blends[1], {}, true}}, 16, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(TriangleMesh(part).stats().open_edges == 0);
    CHECK_THAT(volume(part), WithinAbs(3200., 1e-2));
    CHECK(EdgeFillet::find_blends(part).empty());
}

// A facet of the mesh that faces the given way.
static int facet_facing(const indexed_triangle_set &its, const Vec3d &normal)
{
    for (int f = 0; f < int(its.indices.size()); ++f) {
        const Vec3d p0 = its.vertices[its.indices[f][0]].cast<double>();
        const Vec3d n  = (its.vertices[its.indices[f][1]].cast<double>() - p0).cross(its.vertices[its.indices[f][2]].cast<double>() - p0);
        if (n.norm() > 1e-9 && n.normalized().dot(normal) > 0.9999)
            return f;
    }
    return -1;
}

TEST_CASE("The shape between two named faces is found where it is not by itself", "[EdgeFillet]")
{
    // A chamfer that leaves less of the side of a plate than it is wide itself.
    indexed_triangle_set plate = its_make_cube(20., 20., 3.);
    std::vector<EdgeFillet::SharpEdge> top_edges;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(plate))
        if (std::abs(e.a.z() - 3.) < 1e-6 && std::abs(e.b.z() - 3.) < 1e-6 && std::abs(e.a.x() - 20.) < 1e-6 && std::abs(e.b.x() - 20.) < 1e-6)
            top_edges.push_back(e);
    REQUIRE(top_edges.size() == 1);
    std::string error;
    REQUIRE(apply(plate, top_edges, 2., EdgeFillet::Profile::Chamfer, 16, &error));
    CHECK(EdgeFillet::find_blends(plate).empty());

    const int top  = facet_facing(plate, Vec3d::UnitZ());
    const int side = facet_facing(plate, Vec3d::UnitX());
    REQUIRE(top >= 0);
    REQUIRE(side >= 0);
    EdgeFillet::Blend blend;
    const bool found = EdgeFillet::blend_between(plate, top, side, blend, &error);
    INFO(error);
    REQUIRE(found);
    CHECK(blend.profile == EdgeFillet::Profile::Chamfer);
    CHECK_THAT(blend.size, WithinAbs(2., 0.01));
    CHECK_THAT(blend.edge.length(), WithinAbs(20., 1e-3));
    REQUIRE(blend.restorable());
    REQUIRE(EdgeFillet::restore_edges(plate, {blend}, &error));
    CHECK_THAT(volume(plate), WithinAbs(1200., 1e-2));
    CHECK(TriangleMesh(plate).stats().open_edges == 0);

    // Two faces that meet in an edge have nothing between them, nor have two that never meet.
    CHECK_FALSE(EdgeFillet::blend_between(plate, facet_facing(plate, Vec3d::UnitZ()), facet_facing(plate, Vec3d::UnitX()), blend, &error));
    CHECK_FALSE(error.empty());
    CHECK_FALSE(EdgeFillet::blend_between(plate, facet_facing(plate, Vec3d::UnitZ()), facet_facing(plate, Vec3d(-Vec3d::UnitZ())), blend, &error));
}

TEST_CASE("A rim shaped before is found as one loop", "[EdgeFillet]")
{
    const indexed_triangle_set plain_cylinder = its_make_cylinder(10., 20., 2. * PI / 48.);
    indexed_triangle_set cylinder = plain_cylinder;
    std::vector<EdgeFillet::SharpEdge> top;
    for (const EdgeFillet::SharpEdge &e : EdgeFillet::find_sharp_edges(cylinder))
        if (e.closed && e.path.front().z() > 10.)
            top.push_back(e);
    REQUIRE(top.size() == 1);
    const EdgeFillet::Profile profile = GENERATE(EdgeFillet::Profile::Fillet, EdgeFillet::Profile::Chamfer);
    CAPTURE(int(profile));
    std::string error;
    REQUIRE(apply(cylinder, top, 2., profile, 16, &error));

    const std::vector<EdgeFillet::Blend> blends = EdgeFillet::find_blends(cylinder);
    REQUIRE(blends.size() == 1);
    const EdgeFillet::Blend &blend = blends.front();
    CHECK(blend.edge.closed);
    CHECK(blend.edge.convex);
    CHECK(blend.profile == profile);
    CHECK_THAT(blend.size, WithinAbs(2., 0.02));
    CHECK_THAT(blend.edge.length(), WithinAbs(top.front().length(), 1e-2));
    REQUIRE(blend.restorable());

    SECTION("and made sharp") {
        const bool ok = EdgeFillet::restore_edges(cylinder, blends, &error);
        INFO(error);
        REQUIRE(ok);
        CHECK(TriangleMesh(cylinder).stats().open_edges == 0);
        CHECK_THAT(volume(cylinder), WithinAbs(volume(plain_cylinder), 1e-2));
    }
    SECTION("and made larger and smaller") {
        const double size = GENERATE(1., 3.);
        indexed_triangle_set expected = plain_cylinder;
        REQUIRE(apply(expected, top, size, profile, 16, &error));
        const bool ok = EdgeFillet::apply(cylinder, {}, {}, {{blend, plain(size, profile), false}}, 16, &error);
        INFO(error);
        REQUIRE(ok);
        CHECK(TriangleMesh(cylinder).stats().open_edges == 0);
        CHECK_THAT(volume(cylinder), WithinAbs(volume(expected), 0.05));
    }
}

TEST_CASE("A plain box and a prism have no shaped edges", "[EdgeFillet]")
{
    CHECK(EdgeFillet::find_blends(its_make_cube(20., 20., 20.)).empty());
    CHECK(EdgeFillet::find_blends(its_make_cube(20., 2., 1.)).empty());
    CHECK(EdgeFillet::find_blends(its_make_cylinder(10., 20., 2. * PI / 6.)).empty());
    CHECK(EdgeFillet::find_blends(its_make_cylinder(10., 20., 2. * PI / 90.)).empty());
}

TEST_CASE("An edge is cut on a mesh of many triangles", "[EdgeFillet]")
{
    // A sphere of some 160,000 triangles with one edge rounded on a cube next to it in the same
    // mesh: the work after the cut used to grow with the size of the mesh times the number of
    // triangles it had to fix, which on a model of this size never finished. No time is asked
    // for here, how long it takes depends on the machine: going back to that shows as a test
    // that does not come back.
    indexed_triangle_set mesh = its_make_cube(20., 20., 20.);
    const std::vector<EdgeFillet::SharpEdge> edges = EdgeFillet::find_sharp_edges(mesh);
    indexed_triangle_set sphere = its_make_sphere(10., PI / 280.);
    for (stl_vertex &v : sphere.vertices)
        v += Vec3f(50.f, 0.f, 0.f);
    its_merge(mesh, sphere);
    REQUIRE(mesh.indices.size() > 150000);

    const double before = volume(mesh);
    std::string error;
    const bool ok = apply(mesh, {corner_edge(edges)}, 2., EdgeFillet::Profile::Fillet, 24, &error);
    INFO(error);
    REQUIRE(ok);
    CHECK(TriangleMesh(mesh).stats().open_edges == 0);
    // The corner outside the arc along 20 mm of edge, and the sphere untouched.
    CHECK_THAT(before - volume(mesh), WithinAbs(20. * 4. * (1. - PI / 4.), 0.1));
}

TEST_CASE("A cut that is called off leaves the mesh alone", "[EdgeFillet]")
{
    // The first asking comes before any work, the third from inside the boolean.
    const int give_up_at = GENERATE(1, 3);
    indexed_triangle_set cube = its_make_cube(20., 20., 20.);
    const indexed_triangle_set before = cube;
    const std::vector<EdgeFillet::SharpEdge> edges = EdgeFillet::find_sharp_edges(cube);
    REQUIRE(!edges.empty());

    int asked = 0;
    std::string error = "not touched";
    const bool ok = apply(cube, {edges.front()}, 2., EdgeFillet::Profile::Fillet, 16, &error, {},
                                      [&asked, give_up_at]() { return ++asked >= give_up_at; });
    CHECK_FALSE(ok);
    CHECK(error.empty());
    CHECK(asked == give_up_at);
    CHECK(cube.vertices == before.vertices);
    CHECK(cube.indices == before.indices);

    asked = 0;
    error = "not touched";
    CHECK_FALSE(check({edges.front()}, {}, 2., EdgeFillet::Profile::Fillet, 16, &error, [&asked]() { return ++asked >= 1; }));
    CHECK(error.empty());
}
