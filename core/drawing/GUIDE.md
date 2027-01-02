# How the file is written
"The study", "its text" and "the words of the study" mean STUDY.md and NOTE.md here.

The file has a view `V`, a function `scene(P)` (the 3D parts), a function `page(p)` (words, arrows, sizes), and the values `CAPTION`, `SAYS` and `WORDS`.
No import is needed: `View` and `math` are there. Only the names of this guide can be used, plus range len enumerate zip min max abs sum round sorted reversed int float str list dict tuple set,
`append` `extend` `items`, plain `def`, `lambda`, `for`, `if`, `with`, f-strings and arithmetic. No numpy, no `while`, `class`, `try`, `.format`, `.join`, no name that starts with an underscore, no `**` in a call.
All sizes are millimetres on paper, all angles degrees. The page is at most 160 mm wide and 100 mm high.

## First decide what the reader sees (most figures fail here, not in the drawing)
1. ONE main picture takes most of the page: at least a third, better a half. What acts in the study (forces, feed, light, heat) is drawn IN it.
2. At most about 12 pieces of words. A name is one line of one to four words, beside or on its thing, in the colour of the thing.
   Start values, constants, settings, what is recorded, methods: they stay in the text of the paper, not beside the picture.
3. An equation only when it is the point of the figure, and only one. No panel of only words.
   A name or code that only this study uses (NOTE.md lists them) never stands in the picture: write what it is, in the plain words of NOTE.md.
4. A small panel only for what is compared or changed, at most three. Its states must LOOK different (valve open / valve shut); two pictures that look
   the same say nothing. Do not draw the big scene again. A range (length 2 to 5 cm) is one size line with these words, not dashed outlines.
5. No dashed line through a solid body unless words say what it is. Nothing in the picture that only the caption explains.
6. For everything drawn, ask "which words of the study say this?"; no words, no drawing. Nothing invented: no results, no curve or chart, no people or things that the study does not have,
   no single events when it has only a rate. A state or place with nothing in it is drawn empty.
7. Every part looks like the thing it is. Never a named box with an arrow to the next box.
8. A beam may be drawn as its path. Never draw brightness, fringes, a spot or an image on a surface: such a picture comes only from a calculation.
   The one curve that may be drawn is a form that NOTE.md describes; its title says that it is a sketch ("sketch of ...").
9. Write nothing about the scale or about how the picture is drawn ("to scale", "not to scale", "angles too steep", "fewer drawn"). FI measures the drawing and writes that line itself, under the picture.
10. A range of a quantity (5 to 60 A, 0.2 to 2 degrees) stands on a thing that takes ALL its values. When the picture shows two cases of the quantity (a small and a large one), the range belongs to neither of them:
   write each case's own value or word at it, or let the mark of the range span both. An angle with a value is a part of a circle, `p.line(points, name=...)`, its middle at the corner of the angle, its words beside it: FI measures this arc.
11. An influence ("the rate depends on X") is drawn to the very thing that is changed, not to its neighbour; when that is no thing that can be drawn, leave it out.
12. A thing that is not named by the text (an extra layer, slab, ring or shell) changes what the object is made of: leave it out. A number of things up to thirty that the text gives is the number drawn.

## Then build it finely (two boxes stuck together read as a placeholder)
1. The main thing is built of the three to five parts, or more, that NOTE.md says it has, whatever they are for a thing of its kind (a leaf: blade, veins, stalk; a network: points, links, the one link that is cut; a pump: housing, wheel, inlet, outlet), each with its own name, form and place. What neither text names is not added.
2. Things made by people have round edges: `round_=` about a tenth of the thinnest side. Cut faces, layers and blocks of material stay sharp.
3. Where one part meets another, draw how they are joined, as NOTE.md says it: a branch grows out of the stem and gets thinner, a link ends at the rim of its point, a shaft ends in a bearing. Two bodies never share a face in exactly the same place (a clear one and a solid one least of all): a gap of 0.05 mm, or one body.
4. Two sizes of detail: large forms of 10 mm or more, small ones of 0.4 to 1.5 mm on the parts that matter; nothing under 0.3 mm; none in small copies.
5. Thickness says what it is: a sheet or a skin 0.3 to 0.8 mm, a thread, a link or a wire 0.5 to 1.2, a stem or a rod 1.5 to 3. What NOTE.md calls thin against its neighbour is drawn thin.
6. Things stand on or in something the texts name; a body that floats on white needs a reason.
7. A curve has a point every 3 to 6 degrees, or is a `bend` or `pipe`; no two points closer than the width of the line.
8. At most one see-through sheet over another, and never a large sheet only to mark an area.
9. Words, leaders and arrows keep 1.5 mm from every line and body they do not belong to; the title of a panel stands over its left edge.
10. When a third of the page stays white, make the main thing larger; a small panel whose things come out under 5 mm is left out.

## Full example
Its text: "How fast do glass beads sink in oil? Twelve glass beads are dropped together into a cylinder filled with oil to a depth of 10 cm. Gravity F_g pulls each bead down. The drag F_d acts
against the motion. The sinking speed v is measured. ..."
```python
V = View(120, 84, pitch=16, look=(0, 0, 0), at=(34, 9), unit=("cm", 5))     # 1 cm is drawn 5 mm long
ZOOM = V.spot((94, 48), 6, toward=80)                                       # six times larger, in front of all
CAPTION = "Glass beads sink in a cylinder of oil. Gravity pulls each bead down and the drag acts against its motion."
SAYS = {"bead": 12, "Fg": "enlarged bead down", "Fd": "enlarged bead up", "v": "enlarged bead down"}      # what the study says
WORDS = {"cylinder": "a cylinder filled with oil", "oil": "a cylinder filled with oil", "bead": "Twelve glass beads are dropped together", "glass bead": "Twelve glass beads are dropped together",
         "enlarged bead": "Gravity F_g pulls each bead down", "Fg": "Gravity F_g pulls each bead down", "Fd": "The drag F_d acts against the motion",
         "v": "The sinking speed v is measured", "10 cm": "filled with oil to a depth of 10 cm", "table": "only for the drawing"}


def scene(P):
    glass = P.solid("#D9785F", .3, .5)
    P.block((-24, -14, -4), (24, 14, 0), P.material("wood"), name="table", edge="#8A6A45")
    with P.item("cylinder", "vessel"):
        P.vessel((0, 0, 0), 14, 60, level=50, fill=P.material("oil"), holds="oil")
    for q in P.fill(12, "oil", 1.6, 1.5, keep_off=["oil surface"]):
        P.ball(q, 1.6, glass, name="bead", kind="moving body")
    P.zoom((94, 48), 21, "#FBF1D6")
    with P.placed(ZOOM):
        P.ball((0, 0, 0), 1.0, glass, name="enlarged bead", kind="moving body")

def page(p):
    p.panel("a", "Beads in oil", (2, 80))
    p.panel("b", "Forces on one bead", (66, 80))
    p.dim("oil", "height", "{}", side="left")
    p.labels([("glass bead", "bead"), ("oil", "oil")], x=66, side="right", y=(9, 30))
    p.lens((94, 48), 21, "bead")
    p.arrow("enlarged bead", way="down", kind="force", text="*F*_{g}", length=14)
    p.arrow("enlarged bead", way="up", kind="force", text="*F*_{d}", length=14, col="#1D5F8A")
    p.arrow("enlarged bead", way="down", kind="motion", text="*v*", off=-6)
```
## View and places (`V` is used in both functions)
- x runs right, y away from the reader, z up. `View(width, height, yaw=, pitch=, look=, at=, oblique=, unit=)`; a full page is 160 x 100.
  `look` = world point that lies at page point `at`. Page points (x, y) count from the lower left.
- Vessels, landscapes: `pitch=12..25`, `yaw=-15..-25`. Blocks, walls, layers with sizes: `oblique=(.3, .2)`, no yaw or pitch: the front stays true.
- `unit=("m", 14)`: 1 m is drawn 14 mm long. Needed for sizes and for grain of the right size. Else write no size line.
- `S = V.spot((x, y), scale, toward=0)`: a second place on the page; the origin (0, 0, 0) of what is made there lands on (x, y). `M = V.move(by=, turn=, about=, axis=, scale=)`: a shifted or turned
  body; turn > 0 is anticlockwise. Use both with `with P.placed(S, M):`. `V.ghost(middle)`: round the pale earlier place of a moved body (it then lies behind). `V.proj((x, y, z))`: the page point of a world point.
- The same bodies once more: `with P.placed(S): P.again(["vessel", "liquid", "cell"], "small")` makes "small vessel", "small liquid", "small cell",
  the same contents at the same places; `skip=["cell"]` leaves some out.

## Names and SAYS (the check works with them)
- Every part gets `name="plain word"`, `kind="..."`, or stands in `with P.item("name", "kind"):`. Each call with the same name counts as one more.
  What is only a line of the drawing (a path, an orbit, a ray) gets `kind="path"`, a beam of light `kind="light"`: they are then asked for as a line and as light, not as a body.
  Different things have different names. Use the words of the study. Each part that looks different (each layer, each body) gets its own name: a reader is given the list of names and asks for what is not in it.
  A thing that is shown once more, enlarged or in another panel, gets its first name with one word before it ("bead", "enlarged bead").  `hidden_ok=True`: meant to be hidden or cut off by the page.
- `SAYS`: write it from the study BEFORE you draw. `{"bead": 12}` is a count; `{"heat": "stove -> sheep", "feed": "-> feed pipe", "W": "block down"}` says what
  the arrow with these words joins or where it points (needed for every arrow with words, written without * _ ^ { }). Only this finds an arrow that you yourself gave the wrong way round.
- `WORDS`: for everything on the page, the words of the study that say it, copied exactly (2 to 40 words; one " ... " may join two pieces). A program looks them up in the text.
  A key for every object name, for every arrow's words, for every line's name, and for every other piece of words that is not itself an object's name (labels, sizes, keys; written without * _ ^ { }).
  Panel titles need no key, but hold no digit. A copy made with `P.again` takes the entry of its original.
  Each number in a piece of words must stand in the quote of that very piece. Use the units of the text. For a size with `{}` the key is the size as it is shown ("10 cm"). A size that you type yourself ("60 cm") is compared with the drawing too, in any unit of length.
  A thing that the text does not name but the drawing cannot do without gets exactly "only for the drawing". At most two things may say that, never an arrow, a size or a number; such a thing has no name on
  the page, no arrow and no size on it.
  An arrow without words must have the same kind and the same ends as one with words (or be the grey step arrow).
- `CAPTION`: at most two sentences, no digit. It says of the study only what its text says, and does not explain the drawing (no "the circle shows ..."): titles and labels do that.

## Materials
`P.material(name, col=None)`: clay silt sand soil gravel concrete asphalt rock wood fibre tissue bone crystal ceramic metal polymer rubber ice snow glass water
oil. Take the material it IS, `col=` another colour if needed; never another material. `fade=.6`: the same material gone pale, for a part whose state is not known yet; put
  `p.unknown("name", at)` on it, a large question mark. One material keeps nearly one colour on its top, front and cut face. Other surfaces: `P.solid(colour, rough=.55, spec=.25)` (a plain grey is satin metal, with `rough=.7` paint or card),
`P.clear(colour, a=.1, rim=.45)` glass or pale earlier place, `P.liquid(colour)` to look into, `P.flat(colour, a)` light. `P.shade(colour, f)`: lighter (f > 0), darker.

## Parts (all as `P.name(...)`; all take `name, kind, edge=colour, pt=line width, hidden="dash" | "pale" | "others", hidden_ok`)
- `box(p0, p1, mat, round_=0)`, `block(p0, p1, mat, rough={"-z": 1.2, "+x": .6}, size=9, skin=None)`: broken or natural faces, skin = other upper face
- `layers(p0, p1, [(name, thickness, mat, edge)...], rough=0)` from the bottom up, the names stand in the list, no name= or kind= here; `extrude([(x, z)...], y0, y1, mat)`, `mesh(points, faces, mat, smooth=False)`: any body from its own points,
  `lathe([(along, radius)...], base, axis, mat)` any turned body
- `tube(p0, p1, r, mat, r1=None, wall=None, round_=0)` cylinder, cone, pipe; `pipe(points, r, mat, fill=None)` bent; `rod(points, r, mat)`. Give their points
  in the direction of the flow: arrows into, out of and along them follow it. `bend(points, r)`: a line with round corners; `along(line, .3)`: a point on it.
- `ball(c, r, mat, squash=(1, 1, 1))`, `capsule(c, along, length, r, mat)`, `stone(c, r, mat, seed=1)`, `lens(c, axis, r, thick, rim, mat)`,
  `coil(p0, p1, r, turns, wire, mat)`, `beam(p0, p1, r0, r1, colour, a=.22)` light, `rotor(c, axis, r, mat, blades=6, pitch=0)` stirrer, fan, turbine
- `vessel(base, r, h, level, fill, holds="liquid", lid=None)` makes the items "liquid", "liquid surface" (or your `holds` word) and "lid"
- `person(at, height, turn, pose, look=0, shirt=, trousers=, hair=, build=1, coat=False)`: stand walk reach carry sit; hair short long hat helmet
- `animal(at, size, kind, turn, pose, look=0, coat=)`: dog fox cat mouse sheep pig cow horse deer rabbit; stand walk graze. `bird(at, size, turn, pose)`,
  `fish(at, size, turn)`, `plant(at, height, leaves=9, roots=0)`, `tree(at, height, "broad" | "conifer" | "bare")`, `grass(points, height)`.
  Figures face +x; give each one another `look`, `turn`, pose.
- `fill(n, "body name", r, gap=.5, keep_off=[names], taken=[(point, r)...])`: n even places inside a body; r = half the length for long pieces; taken =
  pieces already there, for a second kind of contents. `scatter(n, (x0, y0, x1, y1), keep_off=[boxes], r=1)`: even places on the ground, as (x, y).
- `cut([names], at, facing, [mats])`: cut open, outer body first, after the bodies are made: all that lies on the side `facing` (a direction) of the plane through the point `at` goes. `zoom((x, y), r, fill)`: background of a zoom circle.

## Page (a place on an object: "bead", ("bead", 3) the third one, ("bead", (x, y, z)) a point in its own mm)
- `p.arrow(start, end, kind, way=, text=, at=, length=, bend=, off=, col=)`. You name the things, the library finds the places:
  `("stove", "sheep", "flow")` from one to the other; `("block", way="down", kind="force")` starts on it; `(end="block", way="left")` ends on it;
  `(end="pipe")` into it, `("pipe")` out of it, `("pipe", way="along")` along it. way: left right up down front back, (dx, dy, dz), or a list: equal arrows,
  one each. at: how far up the body (from the left for an upright way) 0 to 1, "rim", or (x, y, z). off: mm beside the body.
  Every arrow names the thing it starts on or ends on. Only the grey `kind="step"` arrow between two pictures may lie between page points: `p.arrow((60, 40), (70, 40), "step", free="next stage")`.
- kinds: **force** thick; **flow** soft band (liquid, gas, heat, current); **motion** dashed (a body moves); **link** slim (goes to, a rate); **step** grey (next stage).
- `p.load("block", way="left", sizes=(20, 0), n=8, text="pressure", part=(0, 1))`: spread over a face; sizes at its lower or left end and at the other.
  `way="in"` or `"out"`: all round a round body. `p.spin("stirrer", at=.8, r=5, back=False)`: it turns.
- `p.dim("block", "height", "*H* = {}", side="left", off=4)` measures the thing itself, also a small copy; `{}` is filled in. Also "width", "depth",
  `"gap", to="other"`, or two points in its own mm; when the second point lies on another body (the height of a lamp over the floor, a stack of layers as a whole) name that body: `p.dim("lamp", ((0, 0, 40), (0, 0, 0)), "{}", to="floor")`. `part=(0, 1/3)` for "*H*/3"; `off=0`: on the edge. One letter is one length in all panels.
- `p.labels([(words, target, colour)...], x, side="left" | "right", y=(low, high))`: a tidy column with leaders; x = where the words end (left) or start (right); one alone: `p.label(at, "name", "words")`.
- `p.text(at, "words", size=8, col=, ha="left", on=None, plate=None)`: `*x*` italic, `**x**` bold, `^{2}`, `_{a}`, `\n`. `on="wall"`: they lie on that part.
- `p.lens((x, y), r, target, small=1.8)`: rim of a zoom circle, its lines, a small ring of radius `small`; `p.ring(place, r=.9)`: a pivot, a joint; `p.panel(letter, title, (x, y))`,
  `p.axes(at)`, `p.scalebar(at, length, text)`, `p.key(at, [(colour, text)...])`, `p.line(points, dash=(3, 2), name="the words that say what it is")`: a line needs its name.

## Look
- Two or three soft material colours plus grey, one strong accent for what acts: warm #CD8C7C #CC5F4C, blue #7DBBDD #4F86A3, sand #F2D6A8,
  steel #C6CCD1, green #6FA15A, amber #F0AC30. Text #1F2328; coloured words darker: #9A4636 #1D5F8A #8F5E08. White page, one colour per thing.
- `edge=` a darker tone of the part's own colour (`P.shade(col, -.45)`), not black: a fine line round the body; its inner edges are shown by light. Contents: 10 to 40 pieces, each at least 1.5 mm, unlike the liquid.
- Moved body: the solid one is where it is now, the pale one (`P.clear(..., .16, .1)`, in `V.ghost`, no `hidden=`) where it was.
- Letters 8 to 9 pt (8 when you say nothing). Large white areas with small things: make the main picture larger, not the arrows longer.
- The check knows whether places, directions, sizes and counts agree. It does not know whether the picture is good, or whether SAYS is right.
