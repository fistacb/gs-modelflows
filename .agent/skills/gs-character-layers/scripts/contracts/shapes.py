"""What follows from the shape of a part, and which bones a limb has. One table each: no other script lists shapes or limbs of its own."""

SHAPES = dict( # shape: its properties
    wrap="around cloth", tube="around cloth limb", closed="around swells", flare="around fixed", band="around narrow fixed rests",
    strand="around narrow parted", sweep="narrow swells fixed rests parted", cord="narrow swells locks grooves pieces fixed rests parted", attached="narrow swells pieces fixed rests", separate="narrow swells",
    head="body", eye="body", neck="body bare", skin="body bare", ear="body bare limb narrow swells whole", hand="body bare limb narrow swells whole grooves")


def having(quality): return frozenset(s for s,q in SHAPES.items() if quality in q.split())


AROUND,CLOTH,LIMB,SWELLS,NARROW,LOCKS,GROOVES,PIECES,BODY,BARE,WHOLE,FIXED,RESTS,PARTED = map(having,("around","cloth","limb","swells","narrow","locks","grooves","pieces","body","bare","whole","fixed","rests","parted")) # fixed: it has something it is fixed to. rests: that lies further in. parted: what is inside may show through it anywhere.

BONES = dict(head=(),torso=("torso","hips","neck"),arm=("upper_arm","forearm"),leg=("thigh","shin","foot")) # What the skin of a limb consists of, from the trunk outward.
CHAIN = {b:c for c,q in BONES.items() for b in q}
RIG = dict(head=("head",),torso=("chest","pelvis","neck"),arm=("upper_arm","forearm","hand"),leg=("thigh","shin","foot")) # The bones that what lies on a limb can move with.
HANGS = dict(leg=("torso",)) # What a part of the body hangs from: the legs go on below the trunk, so what covers a leg and goes on above it goes around the trunk. An arm is fixed at the side of the trunk, so it is not here.
FALLS = dict(head=("torso",)) # What covers the head and goes on below it goes around the trunk, but only as far as it is seen to reach there.
JOINED = dict(torso=("neck",),shin=("foot",)) # The pose model gives no line for the neck and the foot. Each counts with the bone that it is joined to.
HOME = dict(head="head",ear="head",eye="head",neck="torso",hand="arm") # Where a part of the body belongs. Bare skin belongs to the limb it lies on.


def onward(limbs, *tables):
    """These limbs, and those that they go on to in the tables."""
    return {*limbs,*(k for q in tables for n in limbs for k in q.get(n,()))}
