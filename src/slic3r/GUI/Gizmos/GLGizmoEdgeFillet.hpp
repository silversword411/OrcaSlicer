#pragma once

#include "GLGizmoBase.hpp"
#include "slic3r/GUI/GLModel.hpp"
#include "libslic3r/EdgeFillet.hpp"
#include "libslic3r/Point.hpp"
#include "libslic3r/TriangleMesh.hpp"
#include <array>
#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <wx/event.h>
#include <wx/string.h>
#include <wx/timer.h>

namespace Slic3r {

class ModelObject;
class TriangleMesh;

namespace GUI {

// Fillets, chamfers or coves the edges of a part, each one in its own way.
// The edges the tool can work on are drawn over the model, a click selects them,
// Apply subtracts the matching cutters from the mesh, and fills its inside edges
// (see libslic3r/EdgeFillet.hpp).
// Making the cut, and finding out beforehand whether it can be made, both take long on a large
// mesh. They run as jobs on the worker of the plater, and can be called off.
class GLGizmoEdgeFillet : public GLGizmoBase
{
public:
    GLGizmoEdgeFillet(GLCanvas3D &parent, const std::string &icon_filename, unsigned int sprite_id);
    ~GLGizmoEdgeFillet() override;

    bool on_mouse(const wxMouseEvent &mouse_event) override;
    void data_changed(bool is_serializing) override;

protected:
    bool on_init() override;
    std::string on_get_name() const override;
    bool on_is_activable() const override;
    void on_render() override;
    void on_set_state() override;
    CommonGizmosDataID on_get_requirements() const override;
    void on_render_input_window(float x, float y, float bottom_limit) override;

private:
public:
    // One straight piece of an edge with the faces on its two sides.
    struct EdgePiece
    {
        Vec3d a;
        Vec3d b;
        Vec3d n1;
        Vec3d n2;
    };

private:
    // What is done to an edge, the lengths in millimetres on the bed.
    // An option that is switched off keeps its number, so that ticking a box never changes one.
    struct EdgeSettings : EdgeFillet::EdgeShape
    {
        EdgeSettings();
        // Chamfer: whether it reaches a distance of its own along the second face.
        bool second_distance{false};
        // Chamfer: whether its two edges are rounded.
        bool smoothed{false};
        // Fillet: whether the overhang is held to the maximum.
        bool printable{false};
        // Whether the cut is limited to a part of the edge and has transitions.
        bool limits{false};
        // With limits: whether the size at the far end is another.
        bool end_differs{false};
        // An edge shaped before: whether it is only made sharp again.
        bool sharp{false};
    };

    struct Candidate
    {
        EdgeFillet::SharpEdge edge; // in the coordinates of its part
        // Set for an edge that has been shaped before: the fillet, chamfer or cove there now.
        // `edge` is then the edge the two faces would meet in.
        std::shared_ptr<const EdgeFillet::Blend> blend;
        std::vector<EdgePiece> pieces;
        int  volume_idx{-1};
        bool selected{false};
        // What is done to it once it is picked.
        EdgeSettings shape;
        // Whether it can be cut that way, once that has been looked into:
        // empty when it can, the reason when it cannot.
        bool        checked{false};
        std::string blocked;
    };

    struct CornerCandidate
    {
        EdgeFillet::Corner corner; // in the coordinates of its part
        int  volume_idx{-1};
        bool selected{false};
        // What is done to it once it is picked, the size in millimetres on the bed.
        double              size{2.};
        EdgeFillet::Profile profile{EdgeFillet::Profile::Fillet};
        // Whether it can be cut at the current size and profile, once that has been looked into:
        // empty when it can, the reason when it cannot.
        bool        checked{false};
        std::string blocked;
    };

    // World transformation of the given part of the edited object.
    // From the coordinates the tool works on a part in to the bed, see m_work.
    Transform3d volume_matrix(int volume_idx) const;
    // A part that is scaled by another amount along each of its axes, or sheared, is not worked
    // on as its mesh has it: a round cut made there would be squashed on the bed. It is worked
    // on in the proportions it has on the bed instead: its mesh with this stretch applied, which
    // leaves volume_matrix() nothing but turning and moving. What is cut is brought back by the
    // inverse. The identity for a part that is scaled evenly, which is worked on as it is.
    struct WorkMesh
    {
        Matrix3d stretch{Matrix3d::Identity()};
        // The stretched mesh, none where the stretch is the identity.
        std::shared_ptr<const indexed_triangle_set> its;
    };
    // The stretch every part of the object needs as it is placed now.
    std::vector<Matrix3d> stretches(const ModelObject *mo) const;
    bool                  stretches_stand(const ModelObject *mo) const;
    // The mesh of the part as the tool works on it.
    const indexed_triangle_set &work_its(int volume_idx) const;
    // The part that is selected by itself, -1 when the whole object is selected.
    int selected_volume() const;
    // From where the model has the part to where the scene shows it. The two differ while the
    // part is dragged: the model only follows on release, and what is drawn here is placed by the model.
    Transform3d drag_matrix() const;
    // The mesh and the kind of every part of the object, what the edges found depend on.
    using MeshState = std::vector<std::pair<std::shared_ptr<const TriangleMesh>, bool>>;
    static MeshState mesh_state(const ModelObject *mo);
    // What is done to the edge, or would be were it picked, in the coordinates of its part.
    EdgeFillet::EdgeShape mesh_shape(const Candidate &c) const;
    double                mesh_size(const CornerCandidate &c) const;
    // Makes the edge or the corner the one the panel shows and changes, or neither with -1.
    void set_active(int edge, int corner);
    // The panel was changed: what it shows goes to the active edge or corner, or to all picked.
    void settings_changed(bool to_all_selected = false);
    // Picks the edges the test holds for, with what the panel shows.
    template<class Test> void select_edges(Test test);
    void select_at_height(bool top);
    // Picks the edges around the flat face under the pointer. False if there is none.
    bool select_around_face(const Vec2d &mouse_pos);
    // The dots on the active edge that the limits of its cut are dragged with: where the cut
    // starts, where it has grown to its size, where it starts to shrink, where it ends.
    bool handles_shown() const;
    std::array<Vec3d, 4> handle_positions() const;
    int  handle_under_mouse(const Vec2d &mouse_pos, bool prefer_transition) const;
    void drag_handle(const Vec2d &mouse_pos);
    void render_handles();
    void update_candidates();
    // Looks whether parts of the object, or other objects, touch: sets m_parts_meet and m_objects_meet.
    void update_meeting();
    using Lines = std::vector<std::pair<Vec3d, Vec3d>>;
    // Everything drawn for what is picked, and for what is pointed at.
    void update_models();
    // Only what is drawn for the edge or corner under the pointer.
    void update_hover_models();
    // Adds what Apply would do to the edge or corner to the preview, in world coordinates.
    // `body` is what goes, `added` what is put into an inside edge.
    void add_preview(const Candidate &c, indexed_triangle_set &body, indexed_triangle_set &added, Lines &outline) const;
    void add_preview(const CornerCandidate &c, indexed_triangle_set &body) const;
    // Has m_blocked worked out again, after the given time. With all_again nothing found out
    // before holds any more (another size, profile or scale), otherwise only what is new is looked at.
    void schedule_check(bool all_again, int delay_ms);
    void update_check();
    int  edge_under_mouse(const Vec2d &mouse_pos) const;
    // The part and the facet of it under the pointer, and if asked for the point hit and the normal
    // there, both in the coordinates of the part. False if there is none.
    bool facet_under_mouse(const Vec2d &mouse_pos, int &volume_idx, int &facet, Vec3d *on_face = nullptr, Vec3d *face = nullptr) const;
    // A click while two faces are being picked: the shape between them becomes a picked edge.
    void pick_face(const Vec2d &mouse_pos);
    // The edge shaped before whose surface is under the pointer, -1 if there is none.
    int  blend_under_mouse(const Vec2d &mouse_pos) const;
    // What the panel shows for an edge shaped before when it is picked: the shape it has.
    EdgeSettings blend_settings(const Candidate &c) const;
    int  corner_under_mouse(const Vec2d &mouse_pos) const;
    void render_corner_markers();
    size_t selected_count() const;
    size_t selected_corner_count() const;
    void clear_selection();
    // What a job works on, and what it found. The job owns it, so that it is gone when the job
    // is, also when the job was dropped from the queue of the worker without having been run.
    struct ApplyTask;
    struct CheckTask;
    // Starts the job that makes the cut, finish_apply() puts its outcome into the model.
    void apply();
    void finish_apply(ApplyTask &task);

    std::vector<Candidate> m_candidates;
    const ModelObject     *m_object{nullptr};
    // The part the tool is held to, -1 for all the parts of the object.
    int                    m_only_volume{-1};
    // Set when the scene has changed in some way. The edges are only looked for again when
    // the meshes are not the ones in m_mesh_state any more, so that what is picked is kept otherwise.
    bool                   m_candidates_dirty{true};
    // Holding the meshes keeps their addresses from being given to other meshes.
    MeshState              m_mesh_state;
    // For every part, what the edges were found on.
    std::vector<WorkMesh>  m_work;
    // Whether the press of the left button picked something here, so that its release is kept
    // from the canvas as well, and only then.
    bool                   m_press_consumed{false};
    int                    m_hover_edge{-1};
    // The edge and the corner a click has just let go of. They are not drawn as pointed at
    // until the pointer has left them, or the click would seem to have done nothing.
    int                    m_unpicked_edge{-1};
    int                    m_unpicked_corner{-1};
    // Corners whose tip can be cut on its own, drawn as dots.
    std::vector<CornerCandidate> m_corners;
    int                          m_hover_corner{-1};
    GLModel                      m_marker;

    // Lines in world coordinates.
    GLModel m_all_lines;
    GLModel m_inside_lines;
    // Edges shaped before: the edge the faces would meet in, and the surface that is there now.
    GLModel m_blend_lines;
    GLModel m_blend_faces;
    // For every part, the candidate each facet belongs to as the surface of a shaped edge, or -1.
    std::vector<std::vector<int>> m_blend_of_facet;
    GLModel m_selected_lines;
    GLModel m_hover_line;
    // What Apply would do to the picked and the pointed at edges, for the size currently entered:
    // the material that goes, and the outline of the surface that replaces it.
    GLModel m_preview_body;
    GLModel m_preview_added;
    GLModel m_preview_outline;
    bool    m_models_dirty{true};
    // The same for the edge or corner under the pointer when it is not picked. Kept apart so that
    // moving the pointer does not build the preview of everything picked again.
    GLModel m_hover_body;
    GLModel m_hover_added;
    GLModel m_hover_outline;
    bool    m_hover_dirty{true};
    // The lines of all the edges only change when the edges do, not with every move of the pointer.
    bool    m_all_lines_dirty{true};
    // m_blocked is out of date. Finding it out is slow, so it waits until the size has stopped changing.
    bool                                  m_check_pending{false};
    std::chrono::steady_clock::time_point m_check_due;
    // The jobs under way, if any.
    std::weak_ptr<ApplyTask> m_apply_task;
    std::weak_ptr<CheckTask> m_check_task;
    // When the job of m_check_task was started: the panel says that it is out once it takes long.
    std::chrono::steady_clock::time_point m_check_started;
    // Has the canvas drawn again when it fires. GLCanvas3D::schedule_extra_frame() does not: it
    // only wakes the idle handler, which draws nothing while the canvas is not dirty.
    wxTimer m_redraw_timer;

    // What the panel shows, the lengths in millimetres on the bed: what the active edge or
    // corner is given, and what the next one picked starts with.
    EdgeSettings m_settings;
    // The picked edge or corner that was clicked last, -1 if none.
    int  m_active_edge{-1};
    int  m_active_corner{-1};
    // The handle being dragged, -1 if none.
    int  m_drag_handle{-1};
    // Edges are found on every part on its own, so there is none where two parts meet, or two
    // objects. Whether the boxes around two parts of the object touch, and whether the box of
    // another object touches the one of this: the panel then says what to do about it.
    bool m_parts_meet{false};
    bool m_objects_meet{false};
    // Picking the two faces a shape lies between: -1 when that is not going on, otherwise how
    // many have been clicked, and the first one.
    int m_faces_picked{-1};
    int m_first_face_volume{-1};
    int m_first_face{-1};
    // What the mouse does here, shown by the help button of the panel.
    std::vector<std::pair<wxString, wxString>> m_shortcuts;
    std::string         m_error;
    // Why the current selection cannot be cut at the current size, known before Apply is pressed.
    std::string         m_blocked;
};

} // namespace GUI
} // namespace Slic3r
