"""The names a scene file may use: the one source for the closed form (closed.py), both runners and the guide."""
import math
PLAIN = "range len enumerate zip min max abs sum round sorted int float str list dict tuple set reversed".split()
METHODS = ["append", "extend", "items"] + [q for q in dir(math) if not q.startswith("_")]
SCENE = ("material solid clear liquid flat shade metal box block layers extrude mesh lathe tube pipe rod bend along ball capsule stone lens coil beam rotor vessel person animal "
         "bird fish plant tree grass fill scatter cut zoom item placed again").split()
PAGE = "arrow load spin dim labels label text lens ring panel axes scalebar key line unknown".split()
VIEW = "spot move ghost proj right up".split()
ATTRIBUTES = set(METHODS + SCENE + PAGE + VIEW)
NO_KEYWORD = ("role", "near", "watch", "src")            # they switch checks off
