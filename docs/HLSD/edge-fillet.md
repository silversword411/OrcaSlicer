# Edge tool (fillet, chamfer and cove) — High Level Design

## Purpose and scope

The edge tool is a gizmo that fillets, chamfers or coves the edges of a part in the Prepare view,
and cuts the tips off its corners. Each selected edge has its own settings: profile, size, how
much of the edge is shaped and how the shape fades in and out. Outside (convex) edges are cut
away; inside (concave) edges are filled. Apply replaces the mesh of every part that was changed,
as one undoable step.

An edge that has been shaped already (a fillet, chamfer or cove that is in the mesh) can be given
another shape, or be made sharp again.

A slicer has triangles only. There is no notion of "the edge between these two faces", so the
edges are recovered from the mesh and the shaping is done with mesh booleans.

The toolbar and the undo step call the tool "Fillet / Chamfer", the name the Design tab has for the
same operation on a solid. The code says `EdgeFillet`. This document says "the edge tool".

- Geometry: `src/libslic3r/EdgeFillet.hpp/.cpp`, namespace `EdgeFillet`. No GUI dependencies.
- Gizmo: `src/slic3r/GUI/Gizmos/GLGizmoEdgeFillet.hpp/.cpp`.
- Tests: `tests/libslic3r/test_edge_fillet.cpp`.

## Terminology

The words for edge shapes differ between trades, and some name different shapes in different
trades. This section follows CAD usage, as the Design tab does.

| Term | Meaning here | In the code |
|---|---|---|
| Outside / inside edge | A convex edge, where material is cut away / a concave edge, where material is added | `SharpEdge::convex` |
| Fillet | A rounded edge: an arc tangent to both faces. Used for outside and inside edges alike, as in most CAD programs. Strictly, a *round* is on an outside edge and a *fillet* on an inside one. | `Profile::Fillet` |
| Radius | The size of a fillet | `size` |
| Chamfer | A flat cut across the edge, given as the distance it reaches along each face | `Profile::Chamfer` |
| Two-distance chamfer | A chamfer that reaches a different distance along each face, so it is not at 45 degrees | `size`, `size2` |
| Cove | A concave scoop cut into an outside edge, centred on the edge itself. Not a CAD term; taken from the router bit of that name | `Profile::Cove` |
| Setback | The distance from the edge to where the new surface meets a face. The available setback is the most an edge has room for: the width of the narrower of its two faces | `setback()`, `max_setback` |
| Variable fillet / chamfer | One whose size changes evenly from one end of the edge to the other | `end_size` |
| Transition | The stretch at an end of the cut over which the size grows from nothing | `transition_start`, `transition_end`, `easing` |
| Corner blend | The piece of a sphere that joins three fillets of the same radius. Not a `Blend` | `make_blend_cutter()` |
| Printable fillet | A fillet on an outside edge whose arc is cut short at the end where it would overhang too far, and carries on straight. No established name | `max_overhang_deg` |
| Blend | An edge shaped before: the fillet, chamfer or cove that is in the mesh already, with the edge it replaced | `Blend` |
| Strip | The facets of a blend, running between its two faces | `Blend::facets` |
| Panel | A flat piece of the surface: neighbouring facets with one normal | `Panel` |
| Rung | A panel of a strip, with two straight sides alongside each other | `Rung` |

Words that are easily taken for a term above, because another trade uses them differently:

| Word | Trade | Corresponds to |
|---|---|---|
| Round, roundover, edge blend | Machining, woodworking, some CAD programs | Fillet on an outside edge |
| Bevel | Carpentry, welding | Two-distance chamfer, or a chamfer that takes the whole face. In mesh modellers it also covers fillets |
| Taper | General | Variable fillet or chamfer. Also the narrowing of a whole part, which this tool does not do |
| Fillet | Welding; joinery | A triangular weld in an inside corner; a narrow flat band. Neither is meant here |
| Cove | Architecture | The concave curve where a wall meets a ceiling: a fillet on an inside edge, not a cove as above |

## Finding edges and corners

`find_sharp_edges()` collects the mesh edges whose two facets meet at more than a minimum angle and
chains those that follow one another without a sharp turn (40 degrees) into one `SharpEdge`: the
side of a box, the rim of a cylinder, the outline of a plate with rounded corners. A chain that
returns to its start is a closed loop. An edge is straight (two end points) or curved (a path of
vertices with the two face normals of every piece). `max_setback` is the available setback: the room
on the narrower of the two faces, measured square to the edge.

`find_corners()` reports the points whose tip can be cut on their own: corners where three outside
edges meet, and pointed tips such as the apex of a cone. `max_reach` is the length of the shortest
edge running into the point, measured on the mesh itself so that short edges count.

## How an edge is shaped

Every edge is shaped by one mechanism: a cross section, placed at stations along the edge, swept
into a closed body.

- **Section** (`section_at`): the new profile in the plane square to the edge, from the first face
  to the second. A fillet is an arc tangent to both faces. A chamfer is a line between two
  distances, optionally with its two new edges rounded (`smoothing`). A cove is an arc around the
  edge itself, not tangent to the faces: a scoop out of an outside edge, a quarter round bead in
  an inside one. Every section of one shape has the same number of points, because the sweep
  joins them one to one.
- **Printable fillet** (`max_overhang_deg`): where one end of the arc of a fillet on an outside
  edge hangs over more than that many degrees from the print direction `up`, the arc is kept as
  far as it stays within the limit and carries on straight from there, at that overhang, to the
  face. It is not a guarantee for the whole cut. The arc stays as it is on an inside edge, where
  both of its ends hang over too far, and where the straight part would not reach the face.
- **Stations** (`limited`, `stations`): the places along the edge where a section is put, each with
  the size the cut has there. `limited()` trims the edge to the part that is cut (`inset_start`,
  `inset_end`) and adds stations along the transitions, where the size grows from nothing
  (`transition_start`, `transition_end`, `easing`). `end_size` changes the size evenly from one end
  to the other. A transition of zero ends the cut in a flat face square to the edge.
- **Runs** (`split_runs`): where a curved edge bends more tightly than the cut is wide, the sweep
  would fold over itself. The bend is left out and the stretches on both sides are swept on their
  own, each carrying on straight through where the bend was.
- **Body** (`build_cutter`): the sections joined into a closed mesh. For an outside edge it is a
  cutter: it sticks out of the part by a small margin sideways and at its ends, so that none of its
  faces lies in the plane of a face of the part. For an inside edge it is a filling: it reaches
  into the part by the margin and stops that short of the ends of the edge.

Where three plain fillets of the same radius meet at full size, `apply()` adds a blend cutter that
turns the corner into a piece of a sphere.

### Constraints that shape the code

- Coplanar faces are what mesh booleans handle worst. The margins exist for that reason only.
- A cut with a transition does not shrink to nothing: it ends at a section of `MIN_CUT_SIZE`. A
  section of no size would touch the part along the edge line only.
- The result of the exact boolean has points closer together than single precision can tell
  apart. They are welded, and triangles of no area are resolved, so that the next cut accepts
  the part. Only points of one shell are welded: two shells of the part may lie that close to
  one another without touching, and joining them would leave edges with more than two faces.

## How a corner is cut

A corner or pointed tip is not swept. `make_corner_cutter()` builds one body for it, and `size` is
how far the cut reaches along the edges running into the point, or down the side of a pointed tip.
It cannot be more than `max_reach`.

- **Chamfer**: a flat cut, through the three points that far along the edges of a corner, or square
  to the axis of a pointed tip.
- **Fillet**: on a corner a dome, a piece of the sphere that touches the three edges in those
  points, so that the edges run into it smoothly. On a pointed tip a ball sitting in the tip and
  touching it all around, like a ball in a funnel.
- **Cove**: a ball of radius `size` around the point.

## Edges shaped before

Where an edge has been filleted, chamfered or coved there is no sharp edge to find, only a strip
of facets between two faces. `find_blends()` recognises such strips and gives each as a `Blend`:
the strip, what it is now, and the edge the two faces would meet in when carried on, rebuilt as
a `SharpEdge`. Everything else works on that edge as on any other.

- **Panels and rungs**: the facets are grouped into flat pieces (panels). A rung is a panel with
  two straight sides alongside each other. A strip is a row of rungs joined by gently bent
  sides, between two faces. Rows that follow one another all the way around a bend, as on the rim
  of a cylinder, are joined into one blend whose edge is a loop.
- **What counts as a strip** is a heuristic, kept on the side of finding too little: the strip
  has to turn the surface from the one face to the other exactly; a rung far wider than the one
  next to it is a face, not part of the strip; a flat between two sharp edges is a chamfer only
  if it is narrower than both faces and the faces are not nearly back to back, or every side of
  a prism would be one. `blend_between()` skips those tests for two faces the user names.
- **Making it sharp** (`restore_edges`) is done on the mesh itself, without a boolean: the strip
  is deleted and the hole closed with the two faces carried on to the rebuilt edge
  (`Blend::patch_facets`). A boolean is avoided because what is put back is bounded by the
  planes of the part's own faces. A `Blend` is therefore only good for the mesh it was found on.
  - At an outside edge the faces at the ends of the strip gain a piece as well, up to the end of
    the edge.
  - At an inside edge they give up one, the cross section of the filling. Such a face is made
    anew (`Blend::replaced`): its outline, with the border it had with the strip replaced by the
    two lines to the end of the edge, is triangulated again. A filling made by this tool stops
    short of the ends of the edge, so its end is a small face of its own that is nothing but that
    cross section, and goes altogether.
  - The patch is only taken where it is flat in each face, covers exactly its outline, and has
    the border of what it replaces. Otherwise the blend is not restorable.
- **Changing it** (`apply` with `BlendCut`): a shape that takes in the old one (`takes_in`: same
  profile and no smaller anywhere along the edge, on both faces for a chamfer, with no insets,
  transitions or overhang limit) is cut around the rebuilt edge as it is. Any other change makes
  the edge sharp first.
- **Limits**: a strip that ends in another strip (three fillets meeting in a rounded corner, or
  an inside edge that goes around a bend) cannot be made sharp, so it can only be made larger:
  the strips would have to be restored together with the corner. Two inside edges that end in
  one and the same face are made sharp one at a time, as each has that face made anew for itself.

## Applying

`apply()` unites all cutters into one removal and all fillings into one addition, joins the
addition to the part, then subtracts the removal, with CGAL exact corefinement. The part has to
be a closed, watertight mesh; one that is not is refused with the advice to repair it. The mesh
is left untouched on failure.

`check()` builds the bodies for a selection and tests each on its own: that it can be built at
this size and does not intersect itself. It does not touch the mesh, which lets the gizmo refuse
a size before Apply. It is a preflight, not a promise: uniting the bodies and the booleans
against the part happen in `apply()` only, and can still fail there.

Both take a callback through which a long run is called off.

## The gizmo

- A click picks an edge or corner and gives it the settings the panel shows; a click on a picked
  one lets go of it. The panel edits the one picked last, or the picked one that was
  Shift-clicked. A button copies its settings to all that are picked.
- An edge shaped before is drawn in its own colour, with its surface tinted, and is picked by
  clicking that surface. It starts with the shape it has, and has "Sharp edge" as one more choice
  of profile. "Pick two faces" takes two clicks on faces and picks what lies between them, for a
  shape that was not recognised by itself.
- With the whole object selected the tool works on all of its parts; with one part selected, on
  that part only: the edges of the others are not shown and cannot be picked.
- Edges are found on every part on its own, so there is none where two parts meet. When the
  boxes around two parts of the object touch, the panel says so and offers to open Mesh Boolean,
  which joins them. The tool does not join parts itself: they may have been set up separately on
  purpose, and Mesh Boolean already carries their paint and settings over. For another object
  that touches this one it says to assemble the two first.
- Lengths are entered in millimetres on the bed and converted to the coordinates of each part.
- A part that is scaled by another amount along each axis, or sheared, is not worked on as its
  mesh has it: one length on the bed is not one length in the mesh, and a round cut made there
  would be squashed on the bed. The gizmo works on a copy of the mesh with the stretch of the
  part's transformation applied (`WorkMesh`), so that what is left of the transformation only
  turns and moves. Edges are found, previewed and cut on that copy, and the result is brought
  back by the inverse stretch; vertices the cut left alone keep the exact coordinates they had.
  The library never sees the difference. The cut is true to size at the scale the part had
  when it was made: the mesh is shared by all instances of the object, and scaling the part
  unevenly afterwards stretches the cut with it.
- Every option is a tick box with a number. The box says whether the option is used; ticking or
  unticking it never changes the number, so the library is given 0 for what is switched off. A
  number that is not the one the panel starts with has a reset button beside it.
- With the limits switched on, the active edge has four handles: where the cut starts, where it
  reaches its size, where it starts to shrink and where it ends. Dragging one moves it along the
  edge. A closed loop has no ends, so it has no handles, insets or transitions.
- Checking and applying run as jobs on the worker of the plater. Changing a setting re-checks only
  the edge it belongs to. Apply is off until the check is back, and the panel says that it is
  checking once a check has run for a moment, so that quick ones do not make it flicker.
- Apply changes all parts or none. The job works out the new mesh of every part with a selection
  before any is replaced, and stops at the first that fails. Back on the main thread the result is
  dropped if the object is gone or one of its meshes has changed since; otherwise one undo
  snapshot is taken and the meshes are replaced.
- Painted supports, seams, colours, fuzzy skin and texture displacement, and the UV channel of a
  texture, are cleared on the parts whose mesh Apply replaces: they refer to triangles that no
  longer exist. The parts that were not changed keep theirs. A notification says so when
  something was removed.

## Verification

`tests/libslic3r/test_edge_fillet.cpp` covers the geometry, mostly by the volume a cut removes or
adds on a cube, a cylinder and a cone, where that volume is known exactly:

- finding edges, corners and pointed tips, and finding none on shapes that have none;
- every profile on outside and inside edges and on corners, alone and several at once;
- the options of a cut: two distances, smoothing, insets, transitions with each easing, a size that
  changes along the edge, and the overhang limit;
- bends tighter than the cut, on open edges and on loops;
- a cut on a part that was cut before, and on a mesh with zero area triangles;
- edges shaped before: found again, made sharp, made larger, refused where they cannot be made
  smaller, found between two named faces, and found as one loop on a rim;
- a cut that is called off leaves the mesh alone.

The gizmo has no automated tests.
