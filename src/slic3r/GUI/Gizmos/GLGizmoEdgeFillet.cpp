#include "GLGizmoEdgeFillet.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <glad/gl.h>
#include <imgui.h>
#include <wx/busycursor.h>
#include <wx/utils.h>

#include "libslic3r/BoundingBox.hpp"
#include "libslic3r/Color.hpp"
#include "libslic3r/EdgeFillet.hpp"
#include "libslic3r/Geometry.hpp"
#include "libslic3r/Model.hpp"
#include "libslic3r/ObjectID.hpp"
#include "libslic3r/Point.hpp"
#include "libslic3r/TriangleMesh.hpp"
#include "libslic3r/libslic3r.h"
#include "slic3r/GUI/3DScene.hpp"
#include "slic3r/GUI/Camera.hpp"
#include "slic3r/GUI/CameraUtils.hpp"
#include "slic3r/GUI/GLCanvas3D.hpp"
#include "slic3r/GUI/GLModel.hpp"
#include "slic3r/GUI/GLShader.hpp"
#include "slic3r/GUI/GUI.hpp"
#include "slic3r/GUI/GUI_App.hpp"
#include "slic3r/GUI/GUI_ObjectList.hpp"
#include "slic3r/GUI/Gizmos/GLGizmoBase.hpp"
#include "slic3r/GUI/Gizmos/GLGizmoUtils.hpp"
#include "slic3r/GUI/Gizmos/GLGizmosManager.hpp"
#include "slic3r/GUI/Gizmos/GLGizmosCommon.hpp"
#include "slic3r/GUI/I18N.hpp"
#include "slic3r/GUI/ImGuiWrapper.hpp"
#include "slic3r/GUI/Jobs/Job.hpp"
#include "slic3r/GUI/Jobs/Worker.hpp"
#include "slic3r/GUI/MeshUtils.hpp"
#include "slic3r/GUI/NotificationManager.hpp"
#include "slic3r/GUI/OpenGLManager.hpp"
#include "slic3r/GUI/Plater.hpp"
#include "slic3r/GUI/Selection.hpp"
#include "slic3r/GUI/format.hpp"

namespace Slic3r {
namespace GUI {

namespace {

// How close, in pixels, the pointer has to be to an edge to pick it.
constexpr double PICK_DISTANCE_PX = 8.;
// Number of straight pieces a rounded profile is made of.
constexpr int ROUND_SEGMENTS = 24;
// The lines are drawn slightly off the surface so that the faces do not hide them.
constexpr double LINE_LIFT = 0.03;
// Radius of the dot drawn on a corner, in pixels, and how close the pointer has to be to pick it.
constexpr double MARKER_RADIUS_PX        = 5.;
constexpr double CORNER_PICK_DISTANCE_PX = 10.;

const ColorRGBA EDGE_COLOR     = {0.95f, 0.95f, 0.95f, 1.f};
// Inside edges, which are filled and not cut.
const ColorRGBA INSIDE_EDGE_COLOR = {0.55f, 0.78f, 1.f, 1.f};
// Edges that have been shaped before, and the surface they have now.
const ColorRGBA BLEND_EDGE_COLOR  = {0.85f, 0.6f, 1.f, 1.f};
const ColorRGBA BLEND_FACE_COLOR  = {0.75f, 0.45f, 1.f, 0.4f};
const ColorRGBA HOVER_COLOR    = {1.f, 0.75f, 0.1f, 1.f};
const ColorRGBA SELECTED_COLOR = {0.f, 150.f / 255.f, 136.f / 255.f, 1.f};
const ColorRGBA PREVIEW_BODY_COLOR    = {1.f, 0.25f, 0.2f, 0.45f};
const ColorRGBA PREVIEW_ADDED_COLOR   = {0.2f, 0.8f, 0.35f, 0.45f};
const ColorRGBA PREVIEW_OUTLINE_COLOR = {1.f, 0.9f, 0.3f, 1.f};
// How long a check of the size runs before the panel says that it is running.
const int CHECK_NOTICE_MS = 300;
// The handles at the start and at the end of a cut.
const ColorRGBA START_HANDLE_COLOR = {0.25f, 0.85f, 0.35f, 1.f};
const ColorRGBA END_HANDLE_COLOR   = {0.3f, 0.6f, 1.f, 1.f};
// Shortest piece of an edge a cut is limited to by dragging, in millimetres.
constexpr double MIN_CUT_LENGTH = 0.1;

// The point the given length along the edge.
Vec3d point_along(const EdgeFillet::SharpEdge &edge, double s)
{
    const std::vector<Vec3d> pts = edge.polyline();
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const double length = (pts[i + 1] - pts[i]).norm();
        if (s <= length || i + 2 == pts.size())
            return pts[i] + std::clamp(length > 0. ? s / length : 0., 0., 1.) * (pts[i + 1] - pts[i]);
        s -= length;
    }
    return edge.a;
}

double point_segment_distance(const Vec2d &p, const Vec2d &a, const Vec2d &b)
{
    const Vec2d  ab   = b - a;
    const double len2 = ab.squaredNorm();
    const double t    = len2 > 0. ? std::clamp((p - a).dot(ab) / len2, 0., 1.) : 0.;
    return (p - (a + t * ab)).norm();
}

// Uniform scale applied by the transformation, 1 if it does not scale.
double uniform_scale(const Transform3d &trafo)
{
    const double det = std::abs(trafo.linear().determinant());
    return det > 0. ? std::cbrt(det) : 1.;
}

// Whether the transformation scales by the same amount in every direction, without shearing.
// Only then does a size in millimetres on the bed match a single size in the coordinates of the part,
// and the part is worked on as its mesh has it.
bool scales_evenly(const Transform3d &trafo)
{
    const Matrix3d linear = trafo.linear();
    const double   scale  = uniform_scale(trafo);
    return (linear.transpose() * linear - scale * scale * Matrix3d::Identity()).norm() <= 1e-3 * scale * scale;
}

// What stretches the same way as the transformation and does not turn: with it taken out, the
// transformation only turns, mirrors and moves.
Matrix3d stretch_of(const Transform3d &trafo)
{
    if (scales_evenly(trafo))
        return Matrix3d::Identity();
    const Matrix3d linear = trafo.linear();
    const Eigen::SelfAdjointEigenSolver<Matrix3d> solver(linear.transpose() * linear);
    if (solver.info() != Eigen::Success || solver.eigenvalues().minCoeff() <= 0.)
        return Matrix3d::Identity();
    return solver.eigenvectors() * solver.eigenvalues().cwiseSqrt().asDiagonal() * solver.eigenvectors().transpose();
}

using EdgePiece = GLGizmoEdgeFillet::EdgePiece;

std::vector<EdgePiece> edge_pieces(const EdgeFillet::SharpEdge &edge)
{
    if (!edge.curved())
        return {{edge.a, edge.b, edge.n1, edge.n2}};
    std::vector<EdgePiece> out;
    const std::vector<Vec3d> pts = edge.polyline();
    for (size_t i = 0; i + 1 < pts.size() && i < edge.path_n1.size() && i < edge.path_n2.size(); ++i)
        out.push_back({pts[i], pts[i + 1], edge.path_n1[i], edge.path_n2[i]});
    return out;
}

void init_lines(GLModel &model, const std::vector<std::pair<Vec3d, Vec3d>> &lines, const ColorRGBA &color)
{
    model.reset();
    if (lines.empty())
        return;
    GLModel::Geometry data;
    data.format = {GLModel::Geometry::EPrimitiveType::Lines, GLModel::Geometry::EVertexLayout::P3};
    data.color  = color;
    data.reserve_vertices(2 * lines.size());
    data.reserve_indices(2 * lines.size());
    unsigned int id = 0;
    for (const auto &[a, b] : lines) {
        data.add_vertex(Vec3f(a.cast<float>()));
        data.add_vertex(Vec3f(b.cast<float>()));
        data.add_line(id, id + 1);
        id += 2;
    }
    model.init_from(std::move(data));
}

void init_body(GLModel &model, const indexed_triangle_set &body, const ColorRGBA &color)
{
    model.reset();
    if (body.indices.empty())
        return;
    model.init_from(body);
    model.set_color(color);
}

// The line drawn for a piece of an edge, in world coordinates.
std::pair<Vec3d, Vec3d> piece_line(const Transform3d &trafo, const EdgePiece &piece)
{
    const Vec3d lift = LINE_LIFT * (piece.n1 + piece.n2).normalized();
    return {trafo * (piece.a + lift), trafo * (piece.b + lift)};
}

// How long the size has to stay the same before it is looked into whether it can be cut.
constexpr int CHECK_DELAY_MS = 250;

// Has the job of the task stop as soon as it can, and its outcome thrown away.
template<class Task> void call_off(std::weak_ptr<Task> &task)
{
    if (const std::shared_ptr<Task> running = task.lock())
        running->canceled.store(true);
    task.reset();
}

} // namespace

struct GLGizmoEdgeFillet::ApplyTask
{
    // Set by the gizmo, read by the job.
    std::atomic<bool> canceled{false};
    // The object to cut and the meshes it had when the job was started.
    ObjectID  object_id;
    MeshState mesh_state;
    struct Part
    {
        int volume_idx{-1};
        // In the coordinates of the part.
        std::vector<EdgeFillet::EdgeCut>   edges;
        std::vector<EdgeFillet::CornerCut> corners;
        std::vector<EdgeFillet::BlendCut>  blends;
        indexed_triangle_set               result;
        // What the part is worked on as, where that is not its mesh.
        WorkMesh                           work;
    };
    std::vector<Part> parts;
    // Why the cut could not be made, empty when it was.
    std::string error;
};

struct GLGizmoEdgeFillet::CheckTask
{
    std::atomic<bool> canceled{false};
    // Translated here, not on the worker.
    std::string no_reason;
    struct Item
    {
        // Index into m_corners or into m_candidates.
        bool is_corner{false};
        int  idx{-1};
        // The one of the two that is looked into, in the coordinates of its part.
        EdgeFillet::EdgeCut   edge;
        EdgeFillet::CornerCut corner;
        // The outcome: whether the job got to it, and why it cannot be cut, if it cannot.
        bool        done{false};
        std::string blocked;
    };
    std::vector<Item> items;
};

GLGizmoEdgeFillet::GLGizmoEdgeFillet(GLCanvas3D &parent, const std::string &icon_filename, unsigned int sprite_id)
    : GLGizmoBase(parent, icon_filename, sprite_id)
{
    m_redraw_timer.Bind(wxEVT_TIMER, [this](wxTimerEvent &) { m_parent.set_as_dirty(); });
}

GLGizmoEdgeFillet::~GLGizmoEdgeFillet()
{
    // Their jobs may be finished off after the gizmo is gone.
    call_off(m_apply_task);
    call_off(m_check_task);
}

bool GLGizmoEdgeFillet::on_init()
{
    const wxString shift = GUI::shortkey_shift_prefix();
    m_shortcuts = {
        {_L("Left mouse button"), _L("Select or deselect an edge, corner or tip")},
        {shift + _L("Left mouse button"), _L("Show the numbers of a selected edge, corner or tip")},
        {_L("Left mouse button on a tinted surface"), _L("Select a fillet, chamfer or cove made before, to change it")},
        {_L("Double click on a face"), _L("Select the edges around the face")},
        // TRN The dots are the handles drawn on an edge whose cut is limited to a part of it.
        {_L("Drag a dot"), _L("Move where the cut starts or ends")},
        {shift + _L("Drag a dot"), _L("Move a transition that starts where the cut does")},
    };
    return true;
}

std::string GLGizmoEdgeFillet::on_get_name() const { return _u8L("Fillet / Chamfer"); }

bool GLGizmoEdgeFillet::on_is_activable() const
{
    const Selection &selection = m_parent.get_selection();
    return selection.is_single_full_instance() || selection.is_single_volume();
}

CommonGizmosDataID GLGizmoEdgeFillet::on_get_requirements() const
{
    return CommonGizmosDataID(int(CommonGizmosDataID::SelectionInfo) | int(CommonGizmosDataID::Raycaster));
}

void GLGizmoEdgeFillet::on_set_state()
{
    m_candidates_dirty = true;
    m_hover_edge       = -1;
    m_hover_corner     = -1;
    m_unpicked_edge    = -1;
    m_unpicked_corner  = -1;
    m_active_edge      = -1;
    m_active_corner    = -1;
    m_drag_handle      = -1;
    m_faces_picked     = -1;
    m_press_consumed   = false;
    m_error.clear();
    call_off(m_apply_task);
    call_off(m_check_task);
    if (m_state == EState::Off) {
        m_parts_meet   = false;
        m_objects_meet = false;
        m_candidates.clear();
        m_object      = nullptr;
        m_only_volume = -1;
        m_mesh_state.clear();
        m_work.clear();
        m_all_lines.reset();
        m_inside_lines.reset();
        m_blend_lines.reset();
        m_blend_faces.reset();
        m_blend_of_facet.clear();
        m_preview_added.reset();
        m_hover_added.reset();
        m_selected_lines.reset();
        m_hover_line.reset();
        m_corners.clear();
        m_preview_body.reset();
        m_preview_outline.reset();
        m_hover_body.reset();
        m_hover_outline.reset();
        m_check_pending = false;
        m_blocked.clear();
    }
}

void GLGizmoEdgeFillet::data_changed(bool is_serializing)
{
    // Undo, redo, a reload or another selection. This is also called when nothing about the meshes
    // has changed, so on_render() looks at them before it throws away what was found and picked.
    m_candidates_dirty = true;
}

GLGizmoEdgeFillet::MeshState GLGizmoEdgeFillet::mesh_state(const ModelObject *mo)
{
    MeshState out;
    if (mo != nullptr)
        for (const ModelVolume *mv : mo->volumes)
            out.emplace_back(mv->get_mesh_shared_ptr(), mv->is_model_part());
    return out;
}

int GLGizmoEdgeFillet::selected_volume() const
{
    const Selection &selection = m_parent.get_selection();
    return selection.is_single_volume() ? selection.get_first_volume()->volume_idx() : -1;
}

Transform3d GLGizmoEdgeFillet::volume_matrix(int volume_idx) const
{
    const ModelObject *mo = m_c->selection_info()->model_object();
    const int instance_idx = std::max(m_parent.get_selection().get_instance_idx(), 0);
    if (mo == nullptr || instance_idx >= int(mo->instances.size()) || volume_idx < 0 || volume_idx >= int(mo->volumes.size()))
        return Transform3d::Identity();
    Transform3d matrix = mo->instances[instance_idx]->get_transformation().get_matrix() * mo->volumes[volume_idx]->get_matrix();
    if (volume_idx < int(m_work.size()) && m_work[volume_idx].its)
        matrix.linear() = matrix.linear() * m_work[volume_idx].stretch.inverse();
    return matrix;
}

std::vector<Matrix3d> GLGizmoEdgeFillet::stretches(const ModelObject *mo) const
{
    std::vector<Matrix3d> out;
    const int instance_idx = std::max(m_parent.get_selection().get_instance_idx(), 0);
    if (mo != nullptr && instance_idx < int(mo->instances.size()))
        for (const ModelVolume *mv : mo->volumes)
            out.emplace_back(stretch_of(mo->instances[instance_idx]->get_transformation().get_matrix() * mv->get_matrix()));
    return out;
}

bool GLGizmoEdgeFillet::stretches_stand(const ModelObject *mo) const
{
    const std::vector<Matrix3d> now = stretches(mo);
    if (now.size() != m_work.size())
        return false;
    for (size_t i = 0; i < now.size(); ++i)
        if (!now[i].isApprox(m_work[i].stretch, 1e-6))
            return false;
    return true;
}

const indexed_triangle_set &GLGizmoEdgeFillet::work_its(int volume_idx) const
{
    return m_work[volume_idx].its ? *m_work[volume_idx].its : m_mesh_state[volume_idx].first->its;
}

Transform3d GLGizmoEdgeFillet::drag_matrix() const
{
    const Selection   &selection    = m_parent.get_selection();
    const ModelObject *mo           = m_c->selection_info() != nullptr ? m_c->selection_info()->model_object() : nullptr;
    const int          instance_idx = std::max(selection.get_instance_idx(), 0);
    if (selection.is_empty() || mo == nullptr || instance_idx >= int(mo->instances.size()))
        return Transform3d::Identity();
    return selection.get_first_volume()->get_instance_transformation().get_matrix() *
           mo->instances[instance_idx]->get_transformation().get_matrix().inverse();
}

// The numbers the panel starts with, and the ones its reset buttons bring back.
static const EdgeFillet::EdgeShape DEFAULT_SHAPE = [] {
    EdgeFillet::EdgeShape shape;
    shape.size2            = shape.size;
    shape.smoothing        = 0.5 * shape.size;
    shape.end_size         = shape.size;
    shape.max_overhang_deg = 45.;
    return shape;
}();

GLGizmoEdgeFillet::EdgeSettings::EdgeSettings() : EdgeFillet::EdgeShape(DEFAULT_SHAPE) {}

EdgeFillet::EdgeShape GLGizmoEdgeFillet::mesh_shape(const Candidate &c) const
{
    // The lengths are entered in millimetres on the bed, the mesh may be scaled.
    const Transform3d     trafo    = volume_matrix(c.volume_idx);
    const double          scale    = uniform_scale(trafo);
    const EdgeSettings   &settings = c.selected ? c.shape : m_settings;
    EdgeFillet::EdgeShape shape    = settings;
    // What is switched off is not there for the cut.
    if (!settings.second_distance)
        shape.size2 = 0.;
    if (!settings.smoothed)
        shape.smoothing = 0.;
    if (!settings.printable)
        shape.max_overhang_deg = 0.;
    // A loop has no ends: it may carry the numbers of an edge that has them, from "All edges" or
    // "Use these numbers for all selected".
    const bool limits = settings.limits && !(c.edge.curved() && c.edge.closed);
    if (!limits)
        shape.inset_start = shape.inset_end = shape.transition_start = shape.transition_end = 0.;
    if (!limits || !settings.end_differs)
        shape.end_size = 0.;
    for (double *length : {&shape.size, &shape.size2, &shape.smoothing, &shape.end_size, &shape.inset_start, &shape.inset_end,
                           &shape.transition_start, &shape.transition_end})
        *length /= scale;
    // Up on the bed, as the part sees it.
    shape.up = (trafo.linear().transpose() * Vec3d::UnitZ()).normalized();
    return shape;
}

double GLGizmoEdgeFillet::mesh_size(const CornerCandidate &c) const
{
    return (c.selected ? c.size : m_settings.size) / uniform_scale(volume_matrix(c.volume_idx));
}

void GLGizmoEdgeFillet::set_active(int edge, int corner)
{
    m_active_edge   = edge;
    m_active_corner = corner;
    m_drag_handle   = -1;
    if (edge >= 0)
        m_settings = m_candidates[edge].shape;
    else if (corner >= 0) {
        m_settings.size    = m_corners[corner].size;
        m_settings.profile = m_corners[corner].profile;
    }
    // Only an edge shaped before is made sharp, where that can be done, and only then the panel
    // shows that choice.
    if (edge < 0 || !m_candidates[edge].blend || !m_candidates[edge].blend->restorable())
        m_settings.sharp = false;
}

void GLGizmoEdgeFillet::settings_changed(bool to_all_selected)
{
    for (int i = 0; i < int(m_candidates.size()); ++i)
        if (Candidate &c = m_candidates[i]; c.selected && (to_all_selected || i == m_active_edge)) {
            c.shape       = m_settings;
            c.shape.sharp = m_settings.sharp && c.blend != nullptr;
            c.checked     = false;
        }
    for (int i = 0; i < int(m_corners.size()); ++i)
        if (CornerCandidate &c = m_corners[i]; c.selected && (to_all_selected || i == m_active_corner)) {
            c.size    = m_settings.size;
            c.profile = m_settings.profile;
            c.checked = false;
        }
    // Redraw the preview for the new numbers. Whether they can be cut is looked into once they
    // have stopped changing: it takes too long to be done for every step. What is being looked
    // into right now may be about the old numbers.
    call_off(m_check_task);
    m_models_dirty = true;
    schedule_check(false, CHECK_DELAY_MS);
    m_error.clear();
    m_parent.set_as_dirty();
}

template<class Test> void GLGizmoEdgeFillet::select_edges(Test test)
{
    for (Candidate &c : m_candidates)
        // Not the ones shaped before: their shape is changed one at a time.
        if (!c.selected && !c.blend && test(c)) {
            c.selected    = true;
            c.shape       = m_settings;
            c.shape.sharp = false;
            c.checked     = false;
        }
    m_models_dirty = true;
    schedule_check(false, 0);
    m_error.clear();
    m_parent.set_as_dirty();
}

void GLGizmoEdgeFillet::select_at_height(bool top)
{
    const BoundingBoxf3 &box    = m_parent.get_selection().get_bounding_box();
    const double         height = top ? box.max.z() : box.min.z();
    select_edges([this, height](const Candidate &c) {
        const Transform3d trafo = volume_matrix(c.volume_idx);
        return std::all_of(c.pieces.begin(), c.pieces.end(), [&trafo, height](const EdgePiece &piece) {
            return std::abs((trafo * piece.a).z() - height) < 0.01 && std::abs((trafo * piece.b).z() - height) < 0.01;
        });
    });
}

bool GLGizmoEdgeFillet::select_around_face(const Vec2d &mouse_pos)
{
    int   volume_idx = -1, facet = -1;
    Vec3d on_face = Vec3d::Zero(), face = Vec3d::Zero();
    if (!facet_under_mouse(mouse_pos, volume_idx, facet, &on_face, &face))
        return false;

    // The edges that have the face on one side all along and lie in its plane.
    auto around = [volume_idx, &on_face, &face](const Candidate &c) {
        return c.volume_idx == volume_idx && std::all_of(c.pieces.begin(), c.pieces.end(), [&on_face, &face](const EdgePiece &piece) {
            return (piece.n1.dot(face) > 0.999 || piece.n2.dot(face) > 0.999) && std::abs((piece.a - on_face).dot(face)) < 0.01 &&
                   std::abs((piece.b - on_face).dot(face)) < 0.01;
        });
    };
    if (std::none_of(m_candidates.begin(), m_candidates.end(), around))
        return false;
    select_edges(around);
    return true;
}

bool GLGizmoEdgeFillet::handles_shown() const
{
    if (!m_settings.limits || m_active_edge < 0 || m_active_edge >= int(m_candidates.size()) || !m_apply_task.expired())
        return false;
    const Candidate &c = m_candidates[m_active_edge];
    return c.selected && !(c.edge.curved() && c.edge.closed);
}

std::array<Vec3d, 4> GLGizmoEdgeFillet::handle_positions() const
{
    const Candidate            &c      = m_candidates[m_active_edge];
    const Transform3d           trafo  = volume_matrix(c.volume_idx);
    const EdgeFillet::EdgeShape shape  = mesh_shape(c);
    const double                length = c.edge.length();
    const double                from   = std::clamp(shape.inset_start, 0., length);
    const double                to     = std::clamp(length - shape.inset_end, from, length);
    return {trafo * point_along(c.edge, from), trafo * point_along(c.edge, std::min(from + shape.transition_start, to)),
            trafo * point_along(c.edge, std::max(to - shape.transition_end, from)), trafo * point_along(c.edge, to)};
}

int GLGizmoEdgeFillet::handle_under_mouse(const Vec2d &mouse_pos, bool prefer_transition) const
{
    const Camera              &camera = wxGetApp().plater()->get_camera();
    const std::array<Vec3d, 4> at     = handle_positions();
    int    best     = -1;
    double best_gap = CORNER_PICK_DISTANCE_PX;
    // Where a transition has no length its handle is on top of the one the cut ends with.
    // The latter is tried last, or first, so that it is the one taken, or the one not taken.
    for (int handle : prefer_transition ? std::array<int, 4>{0, 3, 1, 2} : std::array<int, 4>{1, 2, 0, 3}) {
        const double gap = (CameraUtils::project(camera, at[handle]).cast<double>() - mouse_pos).norm();
        if (gap <= best_gap + 0.5) {
            best_gap = std::min(gap, best_gap);
            best     = handle;
        }
    }
    return best;
}

void GLGizmoEdgeFillet::drag_handle(const Vec2d &mouse_pos)
{
    if (!handles_shown() || m_drag_handle < 0)
        return;
    const Candidate   &c      = m_candidates[m_active_edge];
    const Transform3d  trafo  = volume_matrix(c.volume_idx);
    const Camera      &camera = wxGetApp().plater()->get_camera();

    // How far along the edge the place nearest to the pointer on the screen is.
    const std::vector<Vec3d> pts = c.edge.polyline();
    double along = 0., walked = 0., nearest = std::numeric_limits<double>::max();
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const Vec2d  a      = CameraUtils::project(camera, trafo * pts[i]).cast<double>();
        const Vec2d  b      = CameraUtils::project(camera, trafo * pts[i + 1]).cast<double>();
        const double len2   = (b - a).squaredNorm();
        const double t      = len2 > 0. ? std::clamp((mouse_pos - a).dot(b - a) / len2, 0., 1.) : 0.;
        const double length = (pts[i + 1] - pts[i]).norm();
        if (const double gap = (mouse_pos - (a + t * (b - a))).norm(); gap < nearest) {
            nearest = gap;
            along   = walked + t * length;
        }
        walked += length;
    }
    const double scale  = uniform_scale(trafo);
    const double length = walked * scale;
    // In millimetres on the bed, to a hundredth.
    const double at = std::round(along * scale * 100.) / 100.;

    EdgeFillet::EdgeShape &shape = m_settings;
    const double from = shape.inset_start;
    const double to   = length - shape.inset_end;
    switch (m_drag_handle) {
    case 0:
        shape.inset_start      = std::clamp(at, 0., std::max(to - MIN_CUT_LENGTH, 0.));
        shape.transition_start = std::min(shape.transition_start, to - shape.inset_start);
        break;
    case 1: shape.transition_start = std::clamp(at - from, 0., std::max(to - from - shape.transition_end, 0.)); break;
    case 2: shape.transition_end = std::clamp(to - at, 0., std::max(to - from - shape.transition_start, 0.)); break;
    case 3:
        shape.inset_end      = std::clamp(length - at, 0., std::max(length - from - MIN_CUT_LENGTH, 0.));
        shape.transition_end = std::min(shape.transition_end, length - shape.inset_end - from);
        break;
    default: break;
    }
    settings_changed();
}

void GLGizmoEdgeFillet::update_meeting()
{
    m_parts_meet   = false;
    m_objects_meet = false;
    const ModelObject *mo = m_c->selection_info() != nullptr ? m_c->selection_info()->model_object() : nullptr;
    if (mo == nullptr)
        return;
    // Boxes that only just touch count as well: one part standing on another is the usual case.
    const double touching = 0.01;
    std::vector<BoundingBoxf3> boxes;
    for (const ModelVolume *mv : mo->volumes)
        if (mv->is_model_part())
            boxes.emplace_back(mv->mesh().transformed_bounding_box(mv->get_matrix())).offset(touching);
    for (size_t i = 0; i < boxes.size() && !m_parts_meet; ++i)
        for (size_t j = i + 1; j < boxes.size() && !m_parts_meet; ++j)
            m_parts_meet = boxes[i].intersects(boxes[j]);

    const int instance_idx = m_parent.get_selection().get_instance_idx();
    if (instance_idx < 0 || instance_idx >= int(mo->instances.size()))
        return;
    BoundingBoxf3 box = mo->instance_bounding_box(size_t(instance_idx));
    box.offset(touching);
    for (const ModelObject *other : wxGetApp().model().objects) {
        if (other == mo)
            continue;
        for (size_t i = 0; i < other->instances.size() && !m_objects_meet; ++i)
            m_objects_meet = box.intersects(other->instance_bounding_box(i));
    }
}

void GLGizmoEdgeFillet::update_candidates()
{
    m_candidates.clear();
    m_corners.clear();
    m_hover_edge       = -1;
    m_hover_corner     = -1;
    m_unpicked_edge    = -1;
    m_unpicked_corner  = -1;
    m_active_edge      = -1;
    m_active_corner    = -1;
    m_drag_handle      = -1;
    m_faces_picked     = -1;
    m_candidates_dirty = false;
    m_models_dirty     = true;
    m_all_lines_dirty  = true;
    // They are about meshes and edges that are no more.
    call_off(m_apply_task);
    call_off(m_check_task);
    schedule_check(false, 0);
    // Going through a large model takes a moment.
    wxBusyCursor busy;

    const ModelObject *mo = m_c->selection_info() != nullptr ? m_c->selection_info()->model_object() : nullptr;
    m_object      = mo;
    m_only_volume = selected_volume();
    m_mesh_state  = mesh_state(mo);
    m_work.clear();
    update_meeting();
    if (mo == nullptr)
        return;
    for (const Matrix3d &stretch : stretches(mo)) {
        WorkMesh work;
        work.stretch = stretch;
        const ModelVolume *mv = mo->volumes[m_work.size()];
        if (!stretch.isIdentity(0.) && mv->is_model_part()) {
            indexed_triangle_set its = mv->mesh().its;
            for (stl_vertex &v : its.vertices)
                v = (stretch * v.cast<double>()).cast<float>();
            work.its = std::make_shared<const indexed_triangle_set>(std::move(its));
        }
        m_work.emplace_back(std::move(work));
    }
    m_work.resize(mo->volumes.size());

    m_blend_of_facet.assign(mo->volumes.size(), {});
    for (int volume_idx = 0; volume_idx < int(mo->volumes.size()); ++volume_idx) {
        const ModelVolume *mv = mo->volumes[volume_idx];
        // With one part selected the tool works on that part only.
        if (!mv->is_model_part() || (m_only_volume >= 0 && volume_idx != m_only_volume))
            continue;
        const indexed_triangle_set              &its   = work_its(volume_idx);
        const std::vector<EdgeFillet::SharpEdge> edges = EdgeFillet::find_sharp_edges(its);
        m_blend_of_facet[volume_idx].assign(its.indices.size(), -1);
        for (EdgeFillet::Blend &blend : EdgeFillet::find_blends(its)) {
            Candidate c;
            c.edge       = blend.edge;
            c.pieces     = edge_pieces(blend.edge);
            c.volume_idx = volume_idx;
            for (int f : blend.facets)
                m_blend_of_facet[volume_idx][f] = int(m_candidates.size());
            c.blend = std::make_shared<const EdgeFillet::Blend>(std::move(blend));
            m_candidates.emplace_back(std::move(c));
        }
        for (const EdgeFillet::Corner &corner : EdgeFillet::find_corners(its)) {
            CornerCandidate c;
            c.corner     = corner;
            c.volume_idx = volume_idx;
            m_corners.emplace_back(c);
        }
        for (const EdgeFillet::SharpEdge &edge : edges) {
            Candidate c;
            c.edge       = edge;
            c.pieces     = edge_pieces(edge);
            c.volume_idx = volume_idx;
            m_candidates.emplace_back(c);
        }
    }
}

void GLGizmoEdgeFillet::add_preview(const Candidate &c, indexed_triangle_set &body, indexed_triangle_set &added, Lines &outline) const
{
    const Transform3d trafo = volume_matrix(c.volume_idx);
    const EdgeFillet::EdgeShape shape = mesh_shape(c);

    if (c.blend) {
        // What is put back to make the edge sharp, where that is done.
        if ((c.shape.sharp || !EdgeFillet::takes_in(*c.blend, shape)) && c.blend->restorable()) {
            const indexed_triangle_set &its = work_its(c.volume_idx);
            const bool mirrored = trafo.linear().determinant() < 0.;
            // Only the surface the part gains: at an inside edge the rest is what is left of
            // the faces the edge ends in.
            for (size_t k = 0; k < c.blend->patch_gained; ++k) {
                const Vec3i32 &f    = c.blend->patch_facets[k];
                const int      base = int(added.vertices.size());
                for (int i = 0; i < 3; ++i)
                    added.vertices.emplace_back((trafo * (f[i] >= 0 ? Vec3d(its.vertices[f[i]].cast<double>()) : c.blend->patch_points[-1 - f[i]])).cast<float>());
                added.indices.emplace_back(base, mirrored ? base + 2 : base + 1, mirrored ? base + 1 : base + 2);
            }
        }
        if (c.shape.sharp)
            return;
    }

    indexed_triangle_set cutter = EdgeFillet::make_cutter(c.edge, shape, ROUND_SEGMENTS);
    if (cutter.indices.empty())
        return;
    for (stl_vertex &v : cutter.vertices)
        v = (trafo * v.cast<double>()).cast<float>();
    // A mirrored part turns the cutter inside out.
    if (trafo.linear().determinant() < 0.)
        its_flip_triangles(cutter);
    its_merge(c.edge.convex ? body : added, cutter);

    // The new surface: where it meets the two faces all along the edge, and its section
    // at both ends of every stretch that has ends.
    for (const EdgeFillet::SectionStrip &strip : EdgeFillet::profile_strips(c.edge, shape, ROUND_SEGMENTS)) {
        const std::vector<std::vector<Vec3d>> &sections = strip.sections;
        const size_t last = sections.size() - 1;
        for (size_t k = 0; k < (strip.closed ? sections.size() : last); ++k) {
            const std::vector<Vec3d> &from = sections[k];
            const std::vector<Vec3d> &to   = sections[(k + 1) % sections.size()];
            outline.emplace_back(trafo * from.front(), trafo * to.front());
            outline.emplace_back(trafo * from.back(), trafo * to.back());
        }
        if (!strip.closed)
            for (const std::vector<Vec3d> *section : {&sections.front(), &sections.back()})
                for (size_t k = 0; k + 1 < section->size(); ++k)
                    outline.emplace_back(trafo * (*section)[k], trafo * (*section)[k + 1]);
    }
}

void GLGizmoEdgeFillet::add_preview(const CornerCandidate &c, indexed_triangle_set &body) const
{
    const Transform3d trafo = volume_matrix(c.volume_idx);
    indexed_triangle_set cutter = EdgeFillet::make_corner_cutter(c.corner, mesh_size(c), c.selected ? c.profile : m_settings.profile, ROUND_SEGMENTS);
    if (cutter.indices.empty())
        return;
    for (stl_vertex &v : cutter.vertices)
        v = (trafo * v.cast<double>()).cast<float>();
    if (trafo.linear().determinant() < 0.)
        its_flip_triangles(cutter);
    its_merge(body, cutter);
}

void GLGizmoEdgeFillet::update_models()
{
    m_models_dirty = false;

    Lines                all, inside, shaped, selected;
    indexed_triangle_set shaped_faces;
    for (const Candidate &c : m_candidates) {
        if (!m_all_lines_dirty && !c.selected)
            continue;
        const Transform3d trafo = volume_matrix(c.volume_idx);
        for (const EdgePiece &piece : c.pieces) {
            const std::pair<Vec3d, Vec3d> line = piece_line(trafo, piece);
            if (m_all_lines_dirty)
                (c.blend ? shaped : c.edge.convex ? all : inside).emplace_back(line);
            if (c.selected)
                selected.emplace_back(line);
        }
        if (m_all_lines_dirty && c.blend) {
            // The surface it has now, slightly off the part so that it shows.
            const indexed_triangle_set &its      = work_its(c.volume_idx);
            const bool                  mirrored = trafo.linear().determinant() < 0.;
            for (int f : c.blend->facets) {
                const stl_triangle_vertex_indices &face = its.indices[f];
                const Vec3d p0 = its.vertices[face[0]].cast<double>(), p1 = its.vertices[face[1]].cast<double>(), p2 = its.vertices[face[2]].cast<double>();
                const Vec3d lift = LINE_LIFT * (p1 - p0).cross(p2 - p0).normalized();
                const int   base = int(shaped_faces.vertices.size());
                for (const Vec3d &p : {p0, p1, p2})
                    shaped_faces.vertices.emplace_back((trafo * Vec3d(p + lift)).cast<float>());
                shaped_faces.indices.emplace_back(base, mirrored ? base + 2 : base + 1, mirrored ? base + 1 : base + 2);
            }
        }
    }
    if (m_all_lines_dirty) {
        init_lines(m_all_lines, all, EDGE_COLOR);
        init_lines(m_inside_lines, inside, INSIDE_EDGE_COLOR);
        init_lines(m_blend_lines, shaped, BLEND_EDGE_COLOR);
        init_body(m_blend_faces, shaped_faces, BLEND_FACE_COLOR);
    }
    m_all_lines_dirty = false;
    init_lines(m_selected_lines, selected, SELECTED_COLOR);

    // The preview of what is picked.
    indexed_triangle_set body, added;
    Lines                outline;
    for (const Candidate &c : m_candidates)
        if (c.selected)
            add_preview(c, body, added, outline);
    for (const CornerCandidate &c : m_corners)
        if (c.selected)
            add_preview(c, body);
    init_body(m_preview_body, body, PREVIEW_BODY_COLOR);
    init_body(m_preview_added, added, PREVIEW_ADDED_COLOR);
    init_lines(m_preview_outline, outline, PREVIEW_OUTLINE_COLOR);

    // Whether the one under the pointer is picked decides what is drawn for it.
    update_hover_models();
}

void GLGizmoEdgeFillet::update_hover_models()
{
    m_hover_dirty = false;

    Lines                line, outline;
    indexed_triangle_set body, added;
    if (m_hover_edge >= 0 && m_hover_edge < int(m_candidates.size())) {
        const Candidate  &c     = m_candidates[m_hover_edge];
        const Transform3d trafo = volume_matrix(c.volume_idx);
        for (const EdgePiece &piece : c.pieces)
            line.emplace_back(piece_line(trafo, piece));
        // A picked one is in the preview of what is picked already, and one shaped before
        // has no shape to show until it is picked.
        if (!c.selected && !c.blend)
            add_preview(c, body, added, outline);
    }
    if (m_hover_corner >= 0 && m_hover_corner < int(m_corners.size()) && !m_corners[m_hover_corner].selected)
        add_preview(m_corners[m_hover_corner], body);
    init_lines(m_hover_line, line, HOVER_COLOR);
    init_body(m_hover_body, body, PREVIEW_BODY_COLOR);
    init_body(m_hover_added, added, PREVIEW_ADDED_COLOR);
    init_lines(m_hover_outline, outline, PREVIEW_OUTLINE_COLOR);
}

void GLGizmoEdgeFillet::schedule_check(bool all_again, int delay_ms)
{
    if (all_again) {
        call_off(m_check_task);
        for (Candidate &c : m_candidates)
            c.checked = false;
        for (CornerCandidate &c : m_corners)
            c.checked = false;
    }
    m_check_pending = true;
    m_check_due     = std::chrono::steady_clock::now() + std::chrono::milliseconds(delay_ms);
}

// Whether what is picked can be cut at this size, so that it can be said before Apply is pressed.
// Every edge and corner is looked into once for a size and profile, by a job. Until the job is
// back the check stays pending, and on_render() calls this again to take in what it found.
void GLGizmoEdgeFillet::update_check()
{
    m_blocked.clear();

    const std::shared_ptr<CheckTask> task = std::make_shared<CheckTask>();
    // False when it is known that the edge or corner cannot be cut, with the reason in m_blocked.
    // One that has not been looked into yet is left to the job.
    auto fine = [this, &task](int volume_idx, bool checked, const std::string &blocked, CheckTask::Item item) {
        if (!checked) {
            task->items.emplace_back(std::move(item));
            return true;
        }
        m_blocked = blocked;
        return blocked.empty();
    };

    bool can_cut = true;
    for (int i = 0; can_cut && i < int(m_candidates.size()); ++i)
        if (const Candidate &c = m_candidates[i]; c.selected) {
            if (c.blend) {
                if ((c.shape.sharp || !EdgeFillet::takes_in(*c.blend, mesh_shape(c))) && !c.blend->restorable()) {
                    m_blocked = _u8L("A selected edge that was shaped before cannot be made sharp or smaller, or given another profile. It can only be made larger.");
                    can_cut   = false;
                    break;
                }
                // Making it sharp builds no cut that could fail.
                if (c.shape.sharp)
                    continue;
            }
            can_cut = fine(c.volume_idx, c.checked, c.blocked, {false, i, {c.edge, mesh_shape(c)}, {}});
        }
    for (int i = 0; can_cut && i < int(m_corners.size()); ++i)
        if (const CornerCandidate &c = m_corners[i]; c.selected)
            can_cut = fine(c.volume_idx, c.checked, c.blocked, {true, i, {}, {c.corner, mesh_size(c), c.profile}});
    if (!can_cut || task->items.empty()) {
        m_check_pending = false;
        return;
    }

    task->no_reason = _u8L("The selection cannot be cut at this size.");
    m_check_task    = task;
    m_check_started = std::chrono::steady_clock::now();
    queue_job(
        wxGetApp().plater()->get_ui_job_worker(),
        [task](Job::Ctl &ctl) {
            const auto canceled = [&task, &ctl]() { return task->canceled.load() || ctl.was_canceled(); };
            for (CheckTask::Item &item : task->items) {
                const bool can = item.is_corner ? EdgeFillet::check({}, {item.corner}, ROUND_SEGMENTS, &item.blocked, canceled) :
                                                  EdgeFillet::check({item.edge}, {}, ROUND_SEGMENTS, &item.blocked, canceled);
                if (canceled())
                    return;
                if (can)
                    item.blocked.clear();
                else if (item.blocked.empty())
                    item.blocked = task->no_reason;
                item.done = true;
            }
        },
        [this, task](bool /*canceled*/, std::exception_ptr &eptr) {
            // A task that was called off may have outlived the gizmo.
            if (task->canceled.load())
                return;
            m_check_task.reset();
            for (const CheckTask::Item &item : task->items) {
                // Where the library broke down nothing can be cut. What the job did not get to
                // for another reason is looked into again.
                if (!item.done && !eptr)
                    continue;
                bool        &checked = item.is_corner ? m_corners[item.idx].checked : m_candidates[item.idx].checked;
                std::string &blocked = item.is_corner ? m_corners[item.idx].blocked : m_candidates[item.idx].blocked;
                checked = true;
                blocked = item.done ? item.blocked : task->no_reason;
            }
            eptr = nullptr;
            m_parent.set_as_dirty();
            m_parent.request_extra_frame();
        });
}

int GLGizmoEdgeFillet::edge_under_mouse(const Vec2d &mouse_pos) const
{
    const Camera &camera  = wxGetApp().plater()->get_camera();
    const Vec3d   cam_pos = camera.get_position();
    const Vec3d   forward = camera.get_dir_forward();
    const bool    ortho   = camera.get_type() == Camera::EType::Ortho;

    // A large model has tens of thousands of pieces and this runs with every move of the pointer,
    // so the points are put on the screen here, with one matrix, the way CameraUtils::project() does.
    const std::array<int, 4> &viewport = camera.get_viewport();
    const Matrix4d view_projection = camera.get_projection_matrix().matrix() * camera.get_view_matrix().matrix();
    auto on_screen = [&](const Matrix4d &m, const Vec3d &p, Vec2d &out) {
        const Eigen::Vector4d clip = m * Eigen::Vector4d(p.x(), p.y(), p.z(), 1.);
        if (clip.w() <= 0.)
            return false; // behind the viewer
        out.x() = double(viewport[0]) + (clip.x() / clip.w() + 1.) * 0.5 * double(viewport[2]);
        out.y() = double(viewport[3]) - (double(viewport[1]) + (clip.y() / clip.w() + 1.) * 0.5 * double(viewport[3]));
        return true;
    };

    int    best       = -1;
    double best_depth = std::numeric_limits<double>::max();
    int    last_volume = -1;
    Transform3d trafo = Transform3d::Identity();
    Matrix4d    to_screen = view_projection;
    Matrix3d    normal_matrix = Matrix3d::Identity();
    for (int i = 0; i < int(m_candidates.size()); ++i) {
        const Candidate &c = m_candidates[i];
        if (c.volume_idx != last_volume) {
            last_volume   = c.volume_idx;
            trafo         = volume_matrix(c.volume_idx);
            to_screen     = view_projection * trafo.matrix();
            normal_matrix = trafo.linear().inverse().transpose();
        }
        for (const EdgePiece &piece : c.pieces) {
            Vec2d sa, sb;
            if (!on_screen(to_screen, piece.a, sa) || !on_screen(to_screen, piece.b, sb))
                continue;
            if (point_segment_distance(mouse_pos, sa, sb) > PICK_DISTANCE_PX)
                continue;
            // Only the few pieces near the pointer get this far.
            const Vec3d mid = trafo * Vec3d(0.5 * (piece.a + piece.b));
            // A piece with both faces turned away from the viewer is on the far side of the part.
            const Vec3d view = ortho ? forward : Vec3d((mid - cam_pos).normalized());
            if ((normal_matrix * piece.n1).dot(view) > 0. && (normal_matrix * piece.n2).dot(view) > 0.)
                continue;
            const double depth = (mid - cam_pos).dot(forward);
            if (depth < best_depth) {
                best_depth = depth;
                best       = i;
            }
        }
    }
    return best;
}

bool GLGizmoEdgeFillet::facet_under_mouse(const Vec2d &mouse_pos, int &volume_idx, int &facet, Vec3d *on_face, Vec3d *face) const
{
    const ModelObject *mo = m_c->selection_info() != nullptr ? m_c->selection_info()->model_object() : nullptr;
    // After an undo, a redo or a reload m_object may be gone, and what was found on it is stale
    // until on_render() has looked at the object again.
    if (mo == nullptr || mo != m_object || m_candidates_dirty || m_c->raycaster() == nullptr)
        return false;
    const std::vector<const MeshRaycaster *> raycasters = m_c->raycaster()->raycasters();
    // There is one for every part, or one for every volume.
    const bool parts_only = raycasters.size() != mo->volumes.size();

    const Camera &camera  = wxGetApp().plater()->get_camera();
    bool   found   = false;
    double nearest = std::numeric_limits<double>::max();
    size_t next    = 0;
    for (int i = 0; i < int(mo->volumes.size()); ++i) {
        if (parts_only && !mo->volumes[i]->is_model_part())
            continue;
        if (next >= raycasters.size())
            break;
        const MeshRaycaster *raycaster = raycasters[next++];
        if (!mo->volumes[i]->is_model_part() || (m_only_volume >= 0 && i != m_only_volume))
            continue;
        // The ray is cast at the mesh as it is, and what it hits brought to where the tool works.
        const Matrix3d    stretch = i < int(m_work.size()) && m_work[i].its ? m_work[i].stretch : Matrix3d(Matrix3d::Identity());
        Transform3d       trafo   = volume_matrix(i);
        trafo.linear() = trafo.linear() * stretch;
        Vec3f  hit = Vec3f::Zero(), normal = Vec3f::Zero();
        size_t hit_facet = 0;
        if (!raycaster->unproject_on_mesh(mouse_pos, trafo, camera, hit, normal, nullptr, &hit_facet))
            continue;
        const double distance = (camera.get_position() - trafo * hit.cast<double>()).norm();
        if (distance < nearest) {
            nearest    = distance;
            found      = true;
            volume_idx = i;
            facet      = int(hit_facet);
            if (on_face != nullptr)
                *on_face = stretch * hit.cast<double>();
            if (face != nullptr)
                *face = (stretch.inverse() * normal.cast<double>()).normalized();
        }
    }
    return found;
}

int GLGizmoEdgeFillet::blend_under_mouse(const Vec2d &mouse_pos) const
{
    int volume_idx = -1, facet = -1;
    if (!facet_under_mouse(mouse_pos, volume_idx, facet) || volume_idx >= int(m_blend_of_facet.size()) ||
        facet >= int(m_blend_of_facet[volume_idx].size()))
        return -1;
    return m_blend_of_facet[volume_idx][facet];
}

void GLGizmoEdgeFillet::pick_face(const Vec2d &mouse_pos)
{
    int volume_idx = -1, facet = -1;
    if (!facet_under_mouse(mouse_pos, volume_idx, facet))
        return;
    m_error.clear();
    if (m_faces_picked == 0) {
        m_faces_picked      = 1;
        m_first_face_volume = volume_idx;
        m_first_face        = facet;
        return;
    }
    m_faces_picked = -1;
    if (volume_idx != m_first_face_volume) {
        m_error = _u8L("The two faces have to be on the same part.");
        return;
    }
    EdgeFillet::Blend blend;
    if (!EdgeFillet::blend_between(work_its(volume_idx), m_first_face, facet, blend, &m_error))
        return;
    // It may be one that was found already.
    int idx = volume_idx < int(m_blend_of_facet.size()) && !blend.facets.empty() ? m_blend_of_facet[volume_idx][blend.facets.front()] : -1;
    if (idx < 0) {
        idx = int(m_candidates.size());
        Candidate c;
        c.edge       = blend.edge;
        c.pieces     = edge_pieces(blend.edge);
        c.volume_idx = volume_idx;
        for (int f : blend.facets)
            if (m_blend_of_facet[volume_idx][f] < 0)
                m_blend_of_facet[volume_idx][f] = idx;
        c.blend = std::make_shared<const EdgeFillet::Blend>(std::move(blend));
        m_candidates.emplace_back(std::move(c));
        m_all_lines_dirty = true;
    }
    Candidate &c = m_candidates[idx];
    if (!c.selected) {
        c.selected = true;
        c.shape    = blend_settings(c);
        c.checked  = false;
    }
    set_active(idx, -1);
    m_models_dirty = true;
    schedule_check(false, 0);
}

GLGizmoEdgeFillet::EdgeSettings GLGizmoEdgeFillet::blend_settings(const Candidate &c) const
{
    // The lengths of the panel are millimetres on the bed.
    const double scale = uniform_scale(volume_matrix(c.volume_idx));
    EdgeSettings settings;
    settings.profile = c.blend->profile;
    settings.size    = c.blend->size * scale;
    if (c.blend->size2 > 0.) {
        settings.second_distance = true;
        settings.size2           = c.blend->size2 * scale;
    }
    return settings;
}

int GLGizmoEdgeFillet::corner_under_mouse(const Vec2d &mouse_pos) const
{
    const Camera &camera  = wxGetApp().plater()->get_camera();
    const Vec3d   cam_pos = camera.get_position();
    const Vec3d   forward = camera.get_dir_forward();

    int    best       = -1;
    double best_depth = std::numeric_limits<double>::max();
    for (int i = 0; i < int(m_corners.size()); ++i) {
        const CornerCandidate &c     = m_corners[i];
        const Transform3d      trafo = volume_matrix(c.volume_idx);
        const Vec3d            p     = trafo * c.corner.p;
        // A corner pointing away from the viewer is on the far side of the part.
        const Vec3d outward = -(trafo.linear() * c.corner.axis).normalized();
        const Vec3d view    = camera.get_type() == Camera::EType::Ortho ? forward : Vec3d((p - cam_pos).normalized());
        if (outward.dot(view) > 0.5)
            continue;
        if ((CameraUtils::project(camera, p).cast<double>() - mouse_pos).norm() > CORNER_PICK_DISTANCE_PX)
            continue;
        const double depth = (p - cam_pos).dot(forward);
        if (depth < best_depth) {
            best_depth = depth;
            best       = i;
        }
    }
    return best;
}

size_t GLGizmoEdgeFillet::selected_corner_count() const
{
    return std::count_if(m_corners.begin(), m_corners.end(), [](const CornerCandidate &c) { return c.selected; });
}

size_t GLGizmoEdgeFillet::selected_count() const
{
    return std::count_if(m_candidates.begin(), m_candidates.end(), [](const Candidate &c) { return c.selected; });
}

void GLGizmoEdgeFillet::clear_selection()
{
    for (Candidate &c : m_candidates)
        c.selected = false;
    for (CornerCandidate &c : m_corners)
        c.selected = false;
    set_active(-1, -1);
    m_models_dirty = true;
    schedule_check(false, 0);
}

bool GLGizmoEdgeFillet::on_mouse(const wxMouseEvent &mouse_event)
{
    const Vec2d mouse_pos(double(mouse_event.GetX()), double(mouse_event.GetY()));

    if (m_drag_handle >= 0) {
        if (mouse_event.Dragging() && mouse_event.LeftIsDown()) {
            drag_handle(mouse_pos);
            return true;
        }
        // The button was let go of, here or outside the window.
        m_drag_handle = -1;
        if (mouse_event.LeftUp())
            return std::exchange(m_press_consumed, false);
    }

    // A corner is where edges end, so under the pointer there is always an edge as well: the corner wins.
    if (mouse_event.Moving()) {
        int corner = corner_under_mouse(mouse_pos);
        int edge   = corner >= 0 ? -1 : edge_under_mouse(mouse_pos);
        if (corner < 0 && edge < 0)
            edge = blend_under_mouse(mouse_pos);
        // The one just let go of counts as pointed at again once the pointer has left it.
        if (corner == m_unpicked_corner)
            corner = -1;
        else
            m_unpicked_corner = -1;
        if (edge == m_unpicked_edge)
            edge = -1;
        else
            m_unpicked_edge = -1;
        if (corner != m_hover_corner || edge != m_hover_edge) {
            m_hover_corner = corner;
            m_hover_edge   = edge;
            // Only what is drawn for the pointer: the preview of what is picked stays as it is.
            m_hover_dirty  = true;
            m_parent.set_as_dirty();
        }
        return false;
    }

    // Nothing is picked while a cut is being made: it would not be part of that cut.
    // The second press of a double click comes as an event of its own.
    const bool press = mouse_event.LeftDown() || mouse_event.LeftDClick();
    if (press && !mouse_event.CmdDown() && m_apply_task.expired()) {
        if (m_faces_picked >= 0) {
            if (mouse_event.LeftDown())
                pick_face(mouse_pos);
            m_parent.set_as_dirty();
            m_press_consumed = true;
            return true;
        }
        if (handles_shown())
            if (const int handle = handle_under_mouse(mouse_pos, mouse_event.ShiftDown()); handle >= 0) {
                m_drag_handle    = handle;
                m_press_consumed = true;
                return true;
            }
        const int corner = corner_under_mouse(mouse_pos);
        int       edge   = corner >= 0 ? -1 : edge_under_mouse(mouse_pos);
        if (corner < 0 && edge < 0)
            edge = blend_under_mouse(mouse_pos);
        // A click picks, and lets go of what is picked. With Shift it brings what is picked to
        // the panel instead. The second press of a double click has done its work with the first.
        const bool again = mouse_event.LeftDClick();
        const bool show  = mouse_event.ShiftDown();
        m_unpicked_corner = m_unpicked_edge = -1;
        if (!again && corner >= 0) {
            CornerCandidate &c = m_corners[corner];
            if (!c.selected) {
                c.selected = true;
                c.size     = m_settings.size;
                c.profile  = m_settings.profile;
                c.checked  = false;
                set_active(-1, corner);
            } else if (show)
                set_active(-1, corner);
            else {
                c.selected = false;
                if (corner == m_active_corner)
                    set_active(-1, -1);
                m_unpicked_corner = corner;
            }
        } else if (!again && edge >= 0) {
            Candidate &c = m_candidates[edge];
            if (!c.selected) {
                c.selected = true;
                // One shaped before starts with the shape it has.
                c.shape    = c.blend ? blend_settings(c) : m_settings;
                if (!c.blend)
                    c.shape.sharp = false;
                c.checked  = false;
                set_active(edge, -1);
            } else if (show)
                set_active(edge, -1);
            else {
                c.selected = false;
                if (edge == m_active_edge)
                    set_active(-1, -1);
                m_unpicked_edge = edge;
            }
        }
        if (corner >= 0 || edge >= 0) {
            if (!again) {
                m_hover_corner = corner == m_unpicked_corner ? -1 : corner;
                m_hover_edge   = edge == m_unpicked_edge ? -1 : edge;
                m_models_dirty = true;
                m_hover_dirty  = true;
                schedule_check(false, 0);
                m_error.clear();
                m_parent.set_as_dirty();
            }
            m_press_consumed = true;
            return true;
        }
        m_press_consumed = mouse_event.LeftDClick() && select_around_face(mouse_pos);
        if (m_press_consumed)
            return true;
    } else if (press)
        // With Cmd or Ctrl held the click belongs to the canvas, its release as well.
        m_press_consumed = false;
    else if (mouse_event.LeftUp())
        // Do not let the release of a click that picked something change the selection of the scene.
        // A release whose press went to the canvas has to go there too.
        return std::exchange(m_press_consumed, false);

    return false;
}

void GLGizmoEdgeFillet::on_render()
{
    const ModelObject *mo = m_c->selection_info() != nullptr ? m_c->selection_info()->model_object() : nullptr;
    if (mo != m_object || selected_volume() != m_only_volume ||
        (m_candidates_dirty && (mesh_state(mo) != m_mesh_state || !stretches_stand(mo))))
        update_candidates();
    else if (m_candidates_dirty) {
        // The meshes are the same, so the edges and what is picked still stand. The part may have
        // been moved or scaled though: draw everything again and look at the size again.
        m_candidates_dirty = false;
        m_models_dirty     = true;
        m_all_lines_dirty  = true;
        update_meeting();
        schedule_check(true, 0);
    }
    if (m_models_dirty)
        update_models();
    else if (m_hover_dirty)
        update_hover_models();
    // Not while the job is out: its return has this looked at again.
    if (m_check_pending && m_check_task.expired()) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= m_check_due) {
            update_check();
            // The panel may have been drawn for this frame already.
            m_parent.request_extra_frame();
        } else
            m_redraw_timer.StartOnce(int(std::chrono::duration_cast<std::chrono::milliseconds>(m_check_due - now).count()) + 1);
    }
    if (!m_all_lines.is_initialized() && !m_inside_lines.is_initialized() && !m_blend_lines.is_initialized() && m_corners.empty())
        return;
    const Transform3d view_matrix = wxGetApp().plater()->get_camera().get_view_matrix() * drag_matrix();

    // The surfaces of the edges shaped before, tinted. The part hides them where it is in front.
    if (m_blend_faces.is_initialized())
        if (GLShaderProgram *body_shader = wxGetApp().get_shader("gouraud_light"); body_shader != nullptr) {
            body_shader->start_using();
            body_shader->set_uniform("view_model_matrix", view_matrix);
            body_shader->set_uniform("projection_matrix", wxGetApp().plater()->get_camera().get_projection_matrix());
            const Matrix3d view_normal_matrix = view_matrix.matrix().block(0, 0, 3, 3);
            body_shader->set_uniform("view_normal_matrix", view_normal_matrix);
            glsafe(::glEnable(GL_DEPTH_TEST));
            glsafe(::glEnable(GL_BLEND));
            glsafe(::glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA));
            m_blend_faces.render();
            glsafe(::glDisable(GL_BLEND));
            body_shader->stop_using();
        }

    // The material that would be removed or added, see-through and drawn over the part so that
    // the new surface shows.
    if (m_preview_body.is_initialized() || m_hover_body.is_initialized() || m_preview_added.is_initialized() || m_hover_added.is_initialized()) {
        if (GLShaderProgram *body_shader = wxGetApp().get_shader("gouraud_light"); body_shader != nullptr) {
            const Camera &camera = wxGetApp().plater()->get_camera();
            body_shader->start_using();
            body_shader->set_uniform("view_model_matrix", view_matrix);
            body_shader->set_uniform("projection_matrix", camera.get_projection_matrix());
            const Matrix3d view_normal_matrix = view_matrix.matrix().block(0, 0, 3, 3);
            body_shader->set_uniform("view_normal_matrix", view_normal_matrix);
            glsafe(::glDisable(GL_DEPTH_TEST));
            glsafe(::glEnable(GL_BLEND));
            glsafe(::glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA));
            glsafe(::glEnable(GL_CULL_FACE));
            for (GLModel *model : {&m_preview_body, &m_hover_body, &m_preview_added, &m_hover_added})
                if (model->is_initialized())
                    model->render();
            glsafe(::glDisable(GL_BLEND));
            glsafe(::glEnable(GL_DEPTH_TEST));
            body_shader->stop_using();
        }
    }

#if SLIC3R_OPENGL_ES
    GLShaderProgram *shader = wxGetApp().get_shader("dashed_lines");
    const bool thick_shader = false;
#else
    const bool thick_shader = OpenGLManager::get_gl_info().is_core_profile();
    GLShaderProgram *shader = thick_shader ? wxGetApp().get_shader("dashed_thick_lines") : wxGetApp().get_shader("flat");
#endif // SLIC3R_OPENGL_ES
    if (shader == nullptr)
        return;

    shader->start_using();
    const Camera &camera = wxGetApp().plater()->get_camera();
    shader->set_uniform("view_model_matrix", view_matrix);
    shader->set_uniform("projection_matrix", camera.get_projection_matrix());
    if (thick_shader) {
        const std::array<int, 4> &viewport = camera.get_viewport();
        shader->set_uniform("viewport_size", Vec2d(double(viewport[2]), double(viewport[3])));
        shader->set_uniform("gap_size", 0.f);
    }
    auto set_width = [shader, thick_shader](float width) {
        if (thick_shader)
            shader->set_uniform("width", width);
#if !SLIC3R_OPENGL_ES
        else
            glsafe(::glLineWidth(width));
#endif // !SLIC3R_OPENGL_ES
    };

    // Candidates are hidden by the part where it is in front of them...
    glsafe(::glEnable(GL_DEPTH_TEST));
    set_width(1.5f);
    if (m_all_lines.is_initialized())
        m_all_lines.render();
    if (m_inside_lines.is_initialized())
        m_inside_lines.render();
    if (m_blend_lines.is_initialized())
        m_blend_lines.render();

    // ...the picked and the pointed at edges always show.
    glsafe(::glDisable(GL_DEPTH_TEST));
    set_width(3.f);
    if (m_selected_lines.is_initialized())
        m_selected_lines.render();
    if (m_hover_line.is_initialized())
        m_hover_line.render();
    set_width(2.f);
    if (m_preview_outline.is_initialized())
        m_preview_outline.render();
    if (m_hover_outline.is_initialized())
        m_hover_outline.render();
    glsafe(::glEnable(GL_DEPTH_TEST));

#if !SLIC3R_OPENGL_ES
    if (!thick_shader)
        glsafe(::glLineWidth(1.f));
#endif // !SLIC3R_OPENGL_ES
    shader->stop_using();

    render_corner_markers();
}

void GLGizmoEdgeFillet::render_corner_markers()
{
    if (m_corners.empty() && !handles_shown())
        return;
    GLShaderProgram *shader = wxGetApp().get_shader("flat");
    if (shader == nullptr)
        return;
    if (!m_marker.is_initialized())
        m_marker.init_from(its_make_sphere(1., PI / 8.));

    const Camera     &camera = wxGetApp().plater()->get_camera();
    const Transform3d drag   = drag_matrix();
    shader->start_using();
    shader->set_uniform("projection_matrix", camera.get_projection_matrix());

    // A dot that keeps its size on screen whatever the zoom.
    auto draw = [this, shader, &camera](const Vec3d &p, double radius_px, const ColorRGBA &color) {
        // How many pixels 10 mm sideways from the point are.
        const double px_per_mm = (CameraUtils::project(camera, Vec3d(p + 10. * camera.get_dir_right())).cast<double>() -
                                  CameraUtils::project(camera, p).cast<double>()).norm() / 10.;
        if (px_per_mm <= 0.)
            return;
        Transform3d model = Transform3d::Identity();
        model.translate(p);
        model.scale(radius_px / px_per_mm);
        shader->set_uniform("view_model_matrix", camera.get_view_matrix() * model);
        m_marker.set_color(color);
        m_marker.render();
    };

    // Two rounds: the dots of all corners, hidden by the part where it is in front of them,
    // then the picked and the pointed at ones on top of everything.
    for (const bool on_top : {false, true}) {
        if (on_top)
            glsafe(::glDisable(GL_DEPTH_TEST));
        else
            glsafe(::glEnable(GL_DEPTH_TEST));
        for (int i = 0; i < int(m_corners.size()); ++i) {
            const CornerCandidate &c       = m_corners[i];
            const bool             hovered = i == m_hover_corner;
            if ((c.selected || hovered) != on_top)
                continue;
            draw(drag * volume_matrix(c.volume_idx) * c.corner.p, (on_top ? 1.4 : 1.) * MARKER_RADIUS_PX,
                 hovered ? HOVER_COLOR : (c.selected ? SELECTED_COLOR : EDGE_COLOR));
        }
    }
    // The handles of the active edge, the ones of the transitions smaller.
    if (handles_shown()) {
        const std::array<Vec3d, 4> at = handle_positions();
        for (int handle : {0, 3, 1, 2}) {
            const bool end_of_cut = handle == 0 || handle == 3;
            draw(drag * at[handle], (handle == m_drag_handle ? 1.3 : 1.) * (end_of_cut ? 1.5 : 1.) * MARKER_RADIUS_PX,
                 handle < 2 ? START_HANDLE_COLOR : END_HANDLE_COLOR);
        }
    }
    glsafe(::glEnable(GL_DEPTH_TEST));
    shader->stop_using();
}

void GLGizmoEdgeFillet::apply()
{
    m_error.clear();
    const ModelObject *mo = m_c->selection_info()->model_object();
    if (mo == nullptr || !m_apply_task.expired())
        return;

    std::map<int, ApplyTask::Part> by_volume;
    for (const Candidate &c : m_candidates)
        if (c.selected) {
            if (c.blend)
                by_volume[c.volume_idx].blends.push_back({*c.blend, mesh_shape(c), c.shape.sharp});
            else
                by_volume[c.volume_idx].edges.push_back({c.edge, mesh_shape(c)});
        }
    for (const CornerCandidate &c : m_corners)
        if (c.selected)
            by_volume[c.volume_idx].corners.push_back({c.corner, mesh_size(c), c.profile});
    if (by_volume.empty())
        return;

    const std::shared_ptr<ApplyTask> task = std::make_shared<ApplyTask>();
    task->object_id  = mo->id();
    task->mesh_state = mesh_state(mo);
    for (auto &[volume_idx, part] : by_volume) {
        if (volume_idx >= int(mo->volumes.size()))
            return;
        part.volume_idx = volume_idx;
        if (volume_idx < int(m_work.size()))
            part.work = m_work[volume_idx];
        task->parts.emplace_back(std::move(part));
    }

    m_apply_task = task;
    queue_job(
        wxGetApp().plater()->get_ui_job_worker(),
        // Works out every part first, so that either all of them change or none does.
        [task](Job::Ctl &ctl) {
            const auto canceled = [&task, &ctl]() { return task->canceled.load() || ctl.was_canceled(); };
            for (ApplyTask::Part &part : task->parts) {
                const indexed_triangle_set &mesh = task->mesh_state[part.volume_idx].first->its;
                part.result = part.work.its ? *part.work.its : mesh;
                if (!EdgeFillet::apply(part.result, part.edges, part.corners, part.blends, ROUND_SEGMENTS, &task->error, canceled))
                    return;
                if (part.work.its) {
                    // Back to the proportions of the mesh. A vertex the cut left where it was
                    // gets the very coordinates it had, not ones rounded twice on the way.
                    std::map<std::array<float, 3>, size_t> untouched;
                    for (size_t i = 0; i < mesh.vertices.size(); ++i) {
                        const stl_vertex &v = part.work.its->vertices[i];
                        untouched.try_emplace(std::array<float, 3>{v.x(), v.y(), v.z()}, i);
                    }
                    const Matrix3d back = part.work.stretch.inverse();
                    for (stl_vertex &v : part.result.vertices) {
                        const auto it = untouched.find(std::array<float, 3>{v.x(), v.y(), v.z()});
                        v = it != untouched.end() ? mesh.vertices[it->second] : stl_vertex((back * v.cast<double>()).cast<float>());
                    }
                }
            }
        },
        [this, task](bool canceled, std::exception_ptr &eptr) {
            // A task that was called off may have outlived the gizmo.
            if (task->canceled.load())
                return;
            m_apply_task.reset();
            // What the job threw is reported by the worker.
            if (!canceled && !eptr)
                finish_apply(*task);
            m_parent.set_as_dirty();
            m_parent.request_extra_frame();
        });
}

void GLGizmoEdgeFillet::finish_apply(ApplyTask &task)
{
    if (!task.error.empty()) {
        m_error = task.error;
        return;
    }
    // The object may have been changed or deleted while the cut was worked out.
    const ModelObjectPtrs &objects = wxGetApp().model().objects;
    const auto it = std::find_if(objects.begin(), objects.end(), [&task](const ModelObject *o) { return o->id() == task.object_id; });
    if (it == objects.end() || mesh_state(*it) != task.mesh_state)
        return;
    ModelObject *mo         = *it;
    const int    object_idx = int(it - objects.begin());

    Plater *plater = wxGetApp().plater();
    plater->take_snapshot("Fillet / Chamfer");
    bool paint_removed = false;
    for (ApplyTask::Part &part : task.parts) {
        ModelVolume *mv = mo->volumes[part.volume_idx];
        // What is painted on the part, and its texture, refer to triangles that no longer exist.
        // The parts that are not changed keep theirs.
        paint_removed |= mv->is_any_painted() || !mv->texture_uv.empty();
        mv->reset_extra_facets();
        mv->set_mesh(TriangleMesh(std::move(part.result)));
        mv->calculate_convex_hull();
        mv->invalidate_convex_hull_2d();
        mv->set_new_unique_id();
    }
    mo->invalidate_bounding_box();
    mo->ensure_on_bed();

    plater->changed_mesh(object_idx);
    wxGetApp().obj_list()->update_item_error_icon(object_idx, -1);
    if (paint_removed)
        plater->get_notification_manager()->push_notification(NotificationType::CustomSupportsAndSeamRemovedAfterRepair,
                                                              NotificationManager::NotificationLevel::PrintInfoNotificationLevel,
                                                              _u8L("Painting and textures on the changed parts were removed: they do not fit the new shape."));

    m_candidates_dirty = true;
}

void GLGizmoEdgeFillet::on_render_input_window(float x, float y, float bottom_limit)
{
    y = std::min(y, bottom_limit - ImGui::GetWindowHeight());

    static float last_y = 0.f;
    static float last_w = 0.f;

    ImGuiWrapper::push_toolbar_style(m_parent.get_scale());
    GizmoImguiSetNextWIndowPos(x, y, ImGuiCond_Always, 0.f, 0.f);
    GizmoImguiBegin("EdgeFillet", ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar);

    // The cut under way was started with the numbers shown.
    const bool cutting = !m_apply_task.expired();
    m_imgui->disabled_begin(cutting);
    EdgeFillet::EdgeShape &shape   = m_settings;
    bool                   changed = false;

    // The labels of the numbers, all the inputs start right of the widest.
    const wxString size_label = shape.profile == EdgeFillet::Profile::Chamfer ? _L("Distance") : _L("Radius");
    const std::array<wxString, 9> labels{size_label, _L("Second distance"), _L("Smoothing radius"), _L("Maximum overhang"), _L("Start inset"),
                                         _L("Start transition"), _L("End inset"), _L("End transition"), _L("Size at the end")};
    float label_width = 0.f;
    for (const wxString &label : labels)
        label_width = std::max(label_width, ImGuiWrapper::calc_text_size(label).x);
    label_width += m_imgui->scaled(1.f);
    // A length in millimetres, or an angle, with a button that brings back the number it started with.
    auto input = [this, label_width, &changed](const wxString &label, const char *id, double &value, double initial, double min, double max,
                                               const char *format = "%.2f mm") {
        ImGui::AlignTextToFramePadding();
        m_imgui->text(label);
        ImGui::SameLine(label_width);
        ImGui::PushItemWidth(m_imgui->scaled(10.f));
        float entered = float(value);
        ImGui::InputFloat(id, &entered, 0.5f, 1.f, format);
        ImGui::PopItemWidth();
        entered = std::clamp(entered, float(min), float(max));
        if (entered != float(value)) {
            value   = double(entered);
            changed = true;
        }
        if (float(value) == float(initial))
            return;
        // Drawn like the reset buttons of the cut gizmo.
        ImGui::SameLine();
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.f);
        ImGui::PushStyleColor(ImGuiCol_Button, {0.f, 0.f, 0.f, 0.f});
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, {0.f, 0.f, 0.f, 0.f});
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, {0.f, 0.f, 0.f, 0.f});
        if (m_imgui->button(wxString(ImGui::RevertBtn) + wxString::FromUTF8(id))) {
            value   = initial;
            changed = true;
        }
        ImGui::PopStyleColor(3);
        ImGui::PopStyleVar();
        if (ImGui::IsItemHovered())
            m_imgui->tooltip(_L("Reset"), ImGui::GetFontSize() * 20.f);
    };
    // A number that only counts, and is only shown, while the box is ticked.
    auto optional = [this, &input, &changed](const wxString &box, bool &wanted, const wxString &label, const char *id, double &value, double initial,
                                              double min, double max, const char *format = "%.2f mm") {
        if (m_imgui->bbl_checkbox(box, wanted))
            changed = true;
        if (wanted)
            input(label, id, value, initial, min, max, format);
    };

    // An edge shaped before can also be made sharp again, and nothing else.
    const Candidate *shaped = m_active_edge >= 0 && m_candidates[m_active_edge].blend ? &m_candidates[m_active_edge] : nullptr;
    const bool       sharp  = shaped != nullptr && m_settings.sharp;
    auto profile_button = [this, &shape, &changed, sharp](const std::string &label, EdgeFillet::Profile profile) {
        if (m_imgui->bbl_radio_button(label.c_str(), !sharp && shape.profile == profile) && (sharp || shape.profile != profile)) {
            shape.profile    = profile;
            m_settings.sharp = false;
            changed          = true;
        }
    };
    profile_button(_u8L("Fillet"), EdgeFillet::Profile::Fillet);
    ImGui::SameLine();
    profile_button(_u8L("Chamfer"), EdgeFillet::Profile::Chamfer);
    ImGui::SameLine();
    // TRN A profile for an edge: a concave scoop cut along it, a quarter circle centred on the edge.
    profile_button(_u8L("Cove"), EdgeFillet::Profile::Cove);
    if (shaped != nullptr) {
        if (shaped->blend->restorable()) {
            ImGui::SameLine();
            // TRN A choice next to Fillet, Chamfer and Cove: remove the shape an edge has and leave it sharp.
            if (m_imgui->bbl_radio_button(_u8L("Sharp edge").c_str(), sharp) && !sharp) {
                m_settings.sharp = true;
                changed          = true;
            }
        }
        const std::string size_now = GUI::format("%.2f", shaped->blend->size * uniform_scale(volume_matrix(shaped->volume_idx)));
        switch (shaped->blend->profile) {
        case EdgeFillet::Profile::Fillet: m_imgui->text(GUI::format_wxstr(_L("This edge has a fillet now, with a radius of %1% mm."), size_now)); break;
        case EdgeFillet::Profile::Chamfer: m_imgui->text(GUI::format_wxstr(_L("This edge is chamfered now, by %1% mm."), size_now)); break;
        case EdgeFillet::Profile::Cove: m_imgui->text(GUI::format_wxstr(_L("This edge has a cove now, with a radius of %1% mm."), size_now)); break;
        }
        if (!shaped->blend->restorable())
            m_imgui->text(_L("It cannot be made sharp or smaller, or given another profile. It can only be made larger."));
    }
    input(size_label, "##edge_fillet_size", shape.size, DEFAULT_SHAPE.size, 0.05, 200.);

    // The rest is about edges, a corner has a size and a profile only.
    const bool for_corner = m_active_corner >= 0;
    const bool for_loop   = m_active_edge >= 0 && m_candidates[m_active_edge].edge.curved() && m_candidates[m_active_edge].edge.closed;
    m_imgui->disabled_end();
    m_imgui->disabled_begin(cutting || for_corner);
    if (shape.profile == EdgeFillet::Profile::Chamfer) {
        optional(_L("Different distance on the second face"), m_settings.second_distance, _L("Second distance"), "##edge_fillet_size2", shape.size2,
                 DEFAULT_SHAPE.size2, 0.05, 200.);
        optional(_L("Round the edges of the chamfer"), m_settings.smoothed, _L("Smoothing radius"), "##edge_fillet_smoothing", shape.smoothing,
                 DEFAULT_SHAPE.smoothing, 0.05, 200.);
    } else if (shape.profile == EdgeFillet::Profile::Fillet)
        optional(_L("Keep printable without support"), m_settings.printable, _L("Maximum overhang"), "##edge_fillet_overhang", shape.max_overhang_deg,
                 DEFAULT_SHAPE.max_overhang_deg, 1., 89., "%.0f°");

    m_imgui->disabled_end();
    // A loop has no ends to stay away from.
    m_imgui->disabled_begin(cutting || for_corner || for_loop);
    if (m_imgui->bbl_checkbox(_L("Insets and transitions"), m_settings.limits))
        changed = true;
    if (m_settings.limits) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(START_HANDLE_COLOR.r(), START_HANDLE_COLOR.g(), START_HANDLE_COLOR.b(), 1.f));
        input(_L("Start inset"), "##edge_fillet_inset_start", shape.inset_start, 0., 0., 10000.);
        input(_L("Start transition"), "##edge_fillet_transition_start", shape.transition_start, 0., 0., 10000.);
        ImGui::PopStyleColor();
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(END_HANDLE_COLOR.r(), END_HANDLE_COLOR.g(), END_HANDLE_COLOR.b(), 1.f));
        input(_L("End inset"), "##edge_fillet_inset_end", shape.inset_end, 0., 0., 10000.);
        input(_L("End transition"), "##edge_fillet_transition_end", shape.transition_end, 0., 0., 10000.);
        ImGui::PopStyleColor();
        int easing = int(shape.easing);
        // TRN The shape of the transition from no cut to the full cut: an even slope, an S curve, or a rounded end.
        if (m_imgui->combo(_L("Transition shape"), {_u8L("Linear"), _u8L("Smooth"), _u8L("Rounded")}, easing) && easing != int(shape.easing)) {
            shape.easing = EdgeFillet::Easing(easing);
            changed      = true;
        }
        optional(_L("Different size at the end"), m_settings.end_differs, _L("Size at the end"), "##edge_fillet_end_size", shape.end_size,
                 DEFAULT_SHAPE.end_size, 0.05, 200.);
    }
    m_imgui->disabled_end();
    if (changed)
        settings_changed();

    const size_t count        = selected_count();
    const size_t corner_count = selected_corner_count();
    if (m_candidates.empty() && m_corners.empty())
        m_imgui->text(_L("No edges found on this part."));
    else {
        // Two messages, each with its own plural forms: one sentence cannot follow two counts.
        if (count > 0)
            m_imgui->text(GUI::format_wxstr(_L_PLURAL("%1% edge selected", "%1% edges selected", count), count));
        if (corner_count > 0)
            m_imgui->text(GUI::format_wxstr(_L_PLURAL("%1% corner or tip selected", "%1% corners or tips selected", corner_count), corner_count));
    }

    m_imgui->disabled_begin(cutting || m_candidates.empty());
    if (m_imgui->button(_L("All edges")))
        select_edges([](const Candidate &) { return true; });
    ImGui::SameLine();
    if (m_imgui->button(_L("Bottom edges")))
        select_at_height(false);
    ImGui::SameLine();
    if (m_imgui->button(_L("Top edges")))
        select_at_height(true);
    m_imgui->disabled_end();
    m_imgui->disabled_begin(cutting || count + corner_count < 2);
    if (m_imgui->button(_L("Use these numbers for all selected")))
        settings_changed(true);
    m_imgui->disabled_end();

    // For a fillet, chamfer or cove that is there but was not found by itself.
    m_imgui->disabled_begin(cutting || m_candidates.empty());
    if (m_faces_picked < 0) {
        if (m_imgui->button(_L("Pick two faces")))
            m_faces_picked = 0;
        if (ImGui::IsItemHovered())
            m_imgui->tooltip(_L("Click the two faces a fillet, chamfer or cove lies between, to change or remove it."), ImGui::GetFontSize() * 20.f);
    } else {
        if (m_imgui->button(_L("Stop picking faces")))
            m_faces_picked = -1;
        m_imgui->text(m_faces_picked == 0 ? _L("Click the first of the two faces.") : _L("Click the second face."));
    }
    m_imgui->disabled_end();

    // Nothing is wrong, so this is no warning: it says why an edge the user looks for is not there.
    if (m_parts_meet) {
        m_imgui->text(_L("Edges are found on each part on its own. To shape the corner\nwhere two parts meet, join the parts with Mesh Boolean first."));
        // Mesh Boolean works on a whole object, with a single part selected it does not open.
        m_imgui->disabled_begin(cutting || !m_parent.get_selection().is_single_full_instance());
        if (m_imgui->button(_L("Open Mesh Boolean")))
            // Not from here: opening it turns this gizmo off, in the middle of drawing its panel.
            wxGetApp().CallAfter([canvas = &m_parent] { canvas->get_gizmos_manager().open_gizmo(GLGizmosManager::EType::MeshBoolean); });
        m_imgui->disabled_end();
    }
    if (m_objects_meet)
        m_imgui->text(_L("Another object touches this one. To shape the corner where\nthey meet, assemble them into one object and join its parts."));

    // How far the cut reaches from the edge onto each face, the yellow lines of the preview.
    // And whether that is more than the narrowest face next to a picked edge has room for.
    double reach    = 0.;
    double tightest = std::numeric_limits<double>::max();
    bool   too_big  = false;
    for (const Candidate &c : m_candidates) {
        if (!c.selected)
            continue;
        const double scale  = uniform_scale(volume_matrix(c.volume_idx));
        const double needed = EdgeFillet::setback(c.edge, mesh_shape(c)) * scale;
        const double room   = c.edge.max_setback * scale;
        reach = std::max(reach, needed);
        if (needed > room + 1e-4) {
            too_big  = true;
            tightest = std::min(tightest, room);
        }
    }
    if (count > 0)
        m_imgui->text(GUI::format_wxstr(_L("Reaches up to %1% mm onto a face"), GUI::format("%.2f", reach)));

    // The same for a corner: its cut cannot reach further along an edge than the edge is long.
    double shortest = std::numeric_limits<double>::max();
    for (const CornerCandidate &c : m_corners) {
        const double room = c.corner.max_reach * uniform_scale(volume_matrix(c.volume_idx));
        if (c.selected && c.size > room + 1e-4)
            shortest = std::min(shortest, room);
    }
    if (shortest != std::numeric_limits<double>::max())
        m_imgui->warning_text(GUI::format_wxstr(_L("This size is larger than the shortest edge at a selected\ncorner or tip, which is only %1% mm long."), GUI::format("%.2f", shortest)));

    if (too_big)
        m_imgui->warning_text(GUI::format_wxstr(_L("This size is larger than the face next to a selected edge,\nwhich is only %1% mm wide. The cut will run past that face."),
                                                GUI::format("%.2f", tightest)));

    // Why the selection cannot be cut. These come as one line, also from libslic3r, and are
    // wrapped here: the panel is as wide as its longest line.
    auto reason = [this](const std::string &text) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImGuiWrapper::COL_WARNING);
        m_imgui->text_wrapped(text, m_imgui->scaled(30.f));
        ImGui::PopStyleColor();
    };
    if (!m_blocked.empty())
        reason(m_blocked);

    if (cutting)
        m_imgui->text(_L("Making the cut, this can take a while..."));
    else if (!m_check_task.expired()) {
        // Says why Apply is off, but only for a check that takes long: a line that comes and
        // goes with every change of a number would make the panel flicker.
        const int waited_ms = int(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - m_check_started).count());
        if (waited_ms >= CHECK_NOTICE_MS)
            m_imgui->text(_L("Checking whether this size can be cut..."));
        else
            m_redraw_timer.StartOnce(CHECK_NOTICE_MS - waited_ms + 1);
    }
    ImGui::Separator();
    // Not while it is still unknown whether the size can be cut.
    GLGizmoUtils::render_tooltip_button(m_imgui, m_parent, m_shortcuts, x, y);
    ImGui::SameLine();
    m_imgui->disabled_begin(cutting || count + corner_count == 0 || !m_blocked.empty() || m_check_pending);
    if (m_imgui->button(_L("Apply")))
        apply();
    m_imgui->disabled_end();
    ImGui::SameLine();
    if (cutting) {
        if (m_imgui->button(_L("Cancel")))
            call_off(m_apply_task);
    } else {
        m_imgui->disabled_begin(count + corner_count == 0);
        if (m_imgui->button(_L("Clear selection"))) {
            clear_selection();
            m_error.clear();
        }
        m_imgui->disabled_end();
    }

    if (!m_error.empty() && m_error != m_blocked)
        reason(m_error);

    const float win_w = ImGui::GetWindowWidth();
    if (last_w != win_w || last_y != y) {
        // ask canvas for another frame to render the window in the correct position
        m_imgui->set_requires_extra_frame();
        m_parent.set_as_dirty();
        m_parent.request_extra_frame();
        last_w = win_w;
        last_y = y;
    }

    GizmoImguiEnd();
    ImGuiWrapper::pop_toolbar_style();
}

} // namespace GUI
} // namespace Slic3r
