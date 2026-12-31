"""The names of the parts and their order from the inside out. Nothing is measured or placed here."""

SIDES = ("R","L")
OTHER = dict(_R="_L",_L="_R")
SUFFIX = ("_R","_L")


def base(n): return n.removesuffix("_R").removesuffix("_L")


def twin(n): return base(n)+OTHER.get(n[-2:],"")


def further_in(name, parts):
    """The parts that come before this one in the order from the inside out. All that asks what lies below what takes it from here."""
    row = sorted(parts,key=lambda n:parts[n]["layer"]); return row[:[parts[n]["layer"] for n in row].index(parts[name]["layer"])]


def inside(name, names, roles):
    """Parts that this one goes around, of its own side."""
    inner = further_in(base(name),roles); return [n for n in names if base(n) in inner and roles[base(n)]["on"] in roles[base(name)]["limbs"] and twin(n)[-2:]!=name[-2:]]


def bands_of(names, roles, name):
    """The bands that are wound around a part."""
    return [n for n in names if roles[base(n)]["shape"]=="band" and roles[base(n)]["host"]==base(name)]


def brims(sheet, roles):
    """Which parts are brims, and what each of them grows out of. A band around the same root goes on below the plate as the root does."""
    sheet.flares = [n for n in sheet.names if roles[base(n)]["shape"]=="flare"]
    for n in sheet.flares:
        for k in [k for k in sheet.names if base(k)==roles[base(n)]["host"]]:
            for m in [k,*bands_of(sheet.names,roles,k)]: sheet.grown.setdefault(m,[]).append(n)
