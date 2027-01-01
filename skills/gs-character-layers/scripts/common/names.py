"""The names of the parts and their order from the inside out. Nothing is measured or placed here."""

SIDES = ("R","L")
OTHER = dict(_R="_L",_L="_R")
SUFFIX = ("_R","_L")


def base(n): return n.removesuffix("_R").removesuffix("_L")


def twin(n): return base(n)+OTHER.get(n[-2:],"")


def side_of(n):
    """_R or _L for what is one of a pair, or else nothing."""
    return n[-2:] if n[-2:] in OTHER else ""


def together(a, b):
    """Whether two things can belong to one another: they are not on different sides."""
    return {side_of(a),side_of(b)}!={*OTHER}


def further_in(name, parts):
    """The parts that come before this one in the order from the inside out. All that asks what lies below what takes it from here."""
    row = sorted(parts,key=lambda n:parts[n]["layer"]); return row[:[parts[n]["layer"] for n in row].index(parts[name]["layer"])]


def inside(name, names, roles):
    """Parts that this one goes around, of its own side."""
    inner = further_in(base(name),roles); return [n for n in names if base(n) in inner and roles[base(n)]["on"] in roles[base(name)]["limbs"] and twin(n)[-2:]!=name[-2:]]


def bands_of(names, roles, name):
    """The bands that are wound around a part."""
    return [n for n in names if roles[base(n)]["shape"]=="band" and roles[base(n)]["host"]==base(name)]


def gaps(names, roles, usual):
    """How far every part keeps from what it covers. Skin has no cloth on it, and a thing in the hand goes around nothing. usual: how far cloth does in this drawing."""
    return {n:usual*(not (roles[base(n)].get("skin") or roles[base(n)]["shape"]=="separate")) for n in names}


def brims(sheet, roles):
    """Which parts are brims, and what each of them grows out of. A band around the same root goes on below the plate as the root does."""
    sheet.flares = [n for n in sheet.names if roles[base(n)]["shape"]=="flare"]
    for n in sheet.flares:
        for k in [k for k in sheet.names if base(k)==roles[base(n)]["host"]]:
            for m in [k,*bands_of(sheet.names,roles,k)]: sheet.grown.setdefault(m,[]).append(n)
