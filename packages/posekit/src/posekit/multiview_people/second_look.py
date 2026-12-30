"""A second look at the ids of a finished clip: who is who after people touched or passed each other.

While a clip runs, an id can move to somebody else where people meet, and nothing later can tell. Afterwards the whole clip
is known. This pass draws no masks; it only renames them:

1. On every ``KEY_EVERY``-th frame the rays of all masks, whatever their ids, are grouped into bodies with a place in 3D.
2. Bodies are followed by place and speed. The clip is cut into parts wherever two bodies come close or one of them is lost.
3. Every part has a few possible assignments of its bodies to people. Three things vote: the look (averaged over a part, with
   what each camera adds to every look removed), speed and place across a cut, and masks that go on through it.
4. The forward-backward algorithm gives the probability of every assignment. A clear winner names the masks of its part; else
   they keep their ids and the part is marked as doubtful.

People whom only one camera sees have no place in 3D and keep the ids of their masks.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise, permutations
from typing import NamedTuple, TypeAlias

import numpy as np
from jaxtyping import Float32, Float64
from numpy import ndarray
from scipy.optimize import linear_sum_assignment

from posekit.multiview_people.rays import RayFan, group_rays
from posekit.multiview_people.rig_identity import box_overlap

KEY_EVERY: int = 5
"""Frames between two groupings of the rays."""
GROUP_M: float = 0.35
"""Largest distance of a mask's rays to the body it belongs to."""
SAME_BODY_IOU: float = 0.6
"""Two masks of one camera whose boxes overlap this much are looked at as one body."""
CLOSE_M: float = 0.6
"""Bodies nearer than this can exchange their masks."""
STEP_M: float = 0.45
"""Largest error of a body's predicted place on the next key frame."""
MIN_KEYS: int = 3
"""Key frames a body needs in a part to count there."""
MAX_PEOPLE: int = 6
"""With more people at once the assignments become too many to compare; the ids stay as they are."""
MAX_ABSENCE: int = 2
"""Key frames a body can be out of sight and still be followed; after that its place says too little."""
LOOK_NEEDED: float = 1.5
"""Log odds by which the look must favour an assignment that contradicts the ids of the masks. Place and speed alone never
exchange two people."""
LOOK_WEIGHT: float = 3.0
"""Log odds per unit of look margin, for a part with ``LOOK_PASSES`` or more detection passes."""
LOOK_PASSES: int = 6
"""Detection passes after which more looks add nothing new."""
MASK_WEIGHT: float = 0.5
"""Log odds of one camera's mask that goes on through a contact: it may slide onto the other person there."""
PLACE_SIGMA_M: float = 0.2
"""Error of a place predicted across a cut, right after it."""
PLACE_DRIFT_M: float = 0.015
"""How much that error grows per frame."""
MAX_LOG_ODDS: float = 6.0
"""No single comparison counts more than this: each can be wrong."""
SHORT_CONTACT: int = 60
"""Frames of contact in which masks that are never lost are trusted. In a longer one, limbs change their owner."""
CLEAR: float = 0.95
"""Probability an assignment needs to rename masks."""


class MaskView(NamedTuple):
    """One mask in one camera and frame."""

    box_xyxy: Float32[ndarray, "4"]
    """Box of the mask, in the camera's pixels."""
    fan: RayFan | None
    """World rays through the box; None without calibration."""


class LookSample(NamedTuple):
    """One detection that shows one person alone."""

    frame: int
    camera: int
    person: int
    vector: Float32[ndarray, "d"]
    """Unit appearance vector."""


ViewKey: TypeAlias = tuple[int, int]
"""``(camera, id of the mask)``."""
Frames: TypeAlias = Sequence[Sequence[Mapping[int, MaskView]]]
"""Per frame and camera, the masks by id."""


@dataclass(slots=True)
class Body:
    """Masks of several cameras that show one body on one key frame."""

    position: Float64[ndarray, "3"]
    members: frozenset[ViewKey]


@dataclass(slots=True)
class Part:
    """A stretch of key frames with the same, separate bodies."""

    first: int
    """First key frame (index into the key frames)."""
    last: int
    """Last key frame."""
    bodies: list[dict[int, Body]]
    """Per body, key frame -> its place and masks."""


@dataclass(frozen=True, slots=True)
class Doubt:
    """A stretch in which it is not clear who is who."""

    first: int
    """First frame."""
    last: int
    """Last frame."""
    people: tuple[int, ...]
    """The ids that may be exchanged."""


@dataclass(slots=True)
class SecondLook:
    """The outcome."""

    names: dict[tuple[int, int, int], int] = field(default_factory=dict)
    """``(frame, camera, id of the mask)`` -> the person, where it differs from that id."""
    doubts: list[Doubt] = field(default_factory=list)
    """Where to look, by first frame."""
    crowded: bool = False
    """More than ``MAX_PEOPLE`` people at once: nothing was compared, and every frame is in doubt."""


def bodies_on(views: Sequence[Mapping[int, MaskView]]) -> list[Body]:
    """Group the masks of one frame into bodies that two or more cameras see."""
    stacks: list[tuple[int, list[int], RayFan]] = []
    for camera, masks in enumerate(views):
        left: list[int] = sorted((i for i, view in masks.items() if view.fan is not None), key=lambda i: -box_area(masks[i].box_xyxy))
        while left:
            main: int = left.pop(0)
            same: list[int] = [i for i in left if box_overlap(masks[main].box_xyxy, masks[i].box_xyxy).iou >= SAME_BODY_IOU]
            left = [i for i in left if i not in same]
            fan: RayFan | None = masks[main].fan
            assert fan is not None
            stacks.append((camera, [main, *same], fan))
    groups: list[tuple[Float64[ndarray, "3"], list[int]]] = []
    for group in group_rays([fan for _, _, fan in stacks], [camera for camera, _, _ in stacks], max_distance_m=GROUP_M):
        # Two rays meet by chance: two cameras are enough only when they already hold the same id.
        if group.position is not None and (len(group.rows) > 2 or set(stacks[group.rows[0]][1]) & set(stacks[group.rows[1]][1])):
            groups.append((group.position, list(group.rows)))
    # An id behind another one is a second id of that body, unless it shows a body of its own to some camera.
    own: list[set[int]] = [{stacks[row][1][0] for row in rows} for _, rows in groups]
    bodies: list[Body] = []
    for n, (position, rows) in enumerate(groups):
        elsewhere: set[int] = set().union(*(ids for m, ids in enumerate(own) if m != n))
        members: set[ViewKey] = {(stacks[row][0], i) for row in rows for k, i in enumerate(stacks[row][1]) if k == 0 or i not in elsewhere}
        bodies.append(Body(position, frozenset(members)))
    return bodies


def box_area(box: Float32[ndarray, "4"]) -> float:
    """Area in square pixels."""
    return float((box[2] - box[0]) * (box[3] - box[1]))


def cut_into_parts(keys: Sequence[Sequence[Body]]) -> list[Part]:
    """Follow the bodies over the key frames, and start a new part wherever it is not certain who goes where."""
    parts: list[Part] = []
    tracks: list[dict[int, Body]] = []
    began: int = 0

    def close(last: int) -> None:
        nonlocal tracks
        kept: list[dict[int, Body]] = [track for track in tracks if len(track) >= MIN_KEYS]
        if kept:
            parts.append(Part(began, last, kept))
        tracks = []

    for key, bodies in enumerate(keys):
        near: bool = any(
            float(np.linalg.norm(a.position - b.position)) < CLOSE_M for n, a in enumerate(bodies) for b in bodies[n + 1 :]
        )
        steps: list[int] | None = None if near else _follow(tracks, bodies, key)
        if steps is None:
            close(key - 1)
            began = key + 1 if near else key
            tracks = [] if near else [{key: body} for body in bodies]
            continue
        for track, body in zip(steps, bodies, strict=True):
            if track < 0:
                tracks.append({key: body})
            else:
                tracks[track][key] = body
    close(len(keys) - 1)
    return parts


def _follow(tracks: Sequence[dict[int, Body]], bodies: Sequence[Body], key: int) -> list[int] | None:
    """The track of every body (-1 for a new one); None when it is not certain: two fit, or somebody is new while another is lost."""
    if not tracks or not bodies:
        return [-1] * len(bodies)
    if any(key - max(track) > MAX_ABSENCE for track in tracks):
        return None  # whoever is here now may be the one who was away
    distance: Float64[ndarray, "t b"] = np.full((len(tracks), len(bodies)), np.inf)
    for t, track in enumerate(tracks):
        last: int = max(track)
        place: Float64[ndarray, "3"] = _predict(track, key)
        distance[t] = [float(np.linalg.norm(place - body.position)) for body in bodies]
        if last < key - 1:
            distance[t] += [0.0 if tracks[t][last].members & body.members else STEP_M for body in bodies]  # back, but with other masks
    found: list[int] = [-1] * len(bodies)
    for t, b in zip(*linear_sum_assignment(np.minimum(distance, 1e3)), strict=True):
        if distance[t, b] <= STEP_M:
            found[int(b)] = int(t)
    for b, t in enumerate(found):
        rivals: Float64[ndarray, "t"] = np.delete(distance[:, b], t) if t >= 0 else distance[:, b]
        if len(rivals) and rivals.min() <= STEP_M:
            return None
    if -1 in found and len({t for t in found if t >= 0}) < len(tracks):
        return None
    return found


def _predict(track: Mapping[int, Body], key: int) -> Float64[ndarray, "3"]:
    """Place at a key frame from the last (or first) places of a track, at constant speed."""
    known: list[int] = sorted(track, key=lambda k: abs(k - key))[:3]
    near, far = known[0], known[-1]
    if near == far:
        return track[near].position
    speed: Float64[ndarray, "3"] = (track[near].position - track[far].position) / (near - far)
    return track[near].position + speed * np.clip(key - near, -3, 3)


def _links(before: Part, after: Part) -> Float64[ndarray, "b a"]:
    """Log odds that a body of one part goes on as a body of a later one."""
    gap: int = max(1, after.first - before.last) * KEY_EVERY
    sigma: float = PLACE_SIGMA_M + PLACE_DRIFT_M * gap
    votes: Float64[ndarray, "b a"] = np.zeros((len(before.bodies), len(after.bodies)))
    for b, old in enumerate(before.bodies):
        for a, new in enumerate(after.bodies):
            miss: float = float(np.linalg.norm(_predict(old, min(new)) - _predict(new, max(old)))) / 2.0
            miss = min(miss, float(np.linalg.norm(_predict(old, min(new)) - new[min(new)].position)))
            votes[b, a] = max(-0.5 * (miss / sigma) ** 2, -MAX_LOG_ODDS)
            shared: set[int] = {camera for camera, _ in _lasting(old, last=True) & _lasting(new, last=False)}
            votes[b, a] += MASK_WEIGHT * len(shared)
    return votes


def _lasting(track: Mapping[int, Body], *, last: bool) -> frozenset[ViewKey]:
    """The masks on a body in most of its last (or first) key frames."""
    ends: list[int] = sorted(track)[-MIN_KEYS:] if last else sorted(track)[:MIN_KEYS]
    count: Counter[ViewKey] = Counter(view for key in ends for view in track[key].members)
    return frozenset(view for view, n in count.items() if 2 * n > len(ends))


def _part_looks(parts: Sequence[Part], looks: Sequence[LookSample]) -> list[list[dict[int, list[Float32[ndarray, "d"]]]]]:
    """Per part and body, the look vectors by camera."""
    by_key: dict[int, list[LookSample]] = defaultdict(list)
    for sample in looks:
        by_key[round(sample.frame / KEY_EVERY)].append(sample)
    found: list[list[dict[int, list[Float32[ndarray, "d"]]]]] = []
    for part in parts:
        rows: list[dict[int, list[Float32[ndarray, "d"]]]] = []
        for track in part.bodies:
            vectors: dict[int, list[Float32[ndarray, "d"]]] = defaultdict(list)
            for key, body in track.items():
                for sample in by_key.get(key, ()):
                    if (sample.camera, sample.person) in body.members:
                        vectors[sample.camera].append(sample.vector)
            rows.append(vectors)
        found.append(rows)
    return found


Assignment: TypeAlias = tuple[int, ...]
"""The person of each body of a part."""


def _look_votes(
    vectors: list[list[dict[int, list[Float32[ndarray, "d"]]]]], belief: list[dict[Assignment, float]], n_people: int
) -> list[Float64[ndarray, "_b p"]]:
    """Log odds of the look, per part, body and person, against what the *other* parts say a person looks like."""
    dim: int = next((len(v) for part in vectors for body in part for seen in body.values() for v in seen), 0)
    n_cameras: int = 1 + max((c for part in vectors for body in part for c in body), default=-1)
    total: Float64[ndarray, "k p c d"] = np.zeros((len(vectors), n_people, n_cameras, max(dim, 1)))
    count: Float64[ndarray, "k p c"] = np.zeros((len(vectors), n_people, n_cameras))
    for k, part in enumerate(vectors):
        sums: list[dict[int, tuple[Float32[ndarray, "d"], int]]] = [{c: (np.sum(seen, axis=0), len(seen)) for c, seen in body.items()} for body in part]
        for assignment, probability in belief[k].items():
            for body, person in enumerate(assignment):
                for camera, (added, passes) in sums[body].items():
                    total[k, person, camera] += probability * added
                    count[k, person, camera] += probability * passes
    total_all, count_all = total.sum(axis=0), count.sum(axis=0)
    votes: list[Float64[ndarray, "_b p"]] = []
    for k, part in enumerate(vectors):
        rest: Float64[ndarray, "p c d"] = total_all - total[k]
        seen_n: Float64[ndarray, "p c"] = count_all - count[k]
        mean: Float64[ndarray, "p c d"] = rest / np.maximum(seen_n, 1e-9)[..., None]
        known: ndarray = seen_n >= 1.0
        vote: Float64[ndarray, "_b p"] = np.zeros((len(part), n_people))
        for body, cameras in enumerate(part):
            for person in range(n_people):
                scores: list[float] = []
                for camera, seen in cameras.items():
                    if known[:, camera].sum() < 2 or not known[person, camera]:
                        continue
                    middle: Float64[ndarray, "d"] = mean[known[:, camera], camera].mean(axis=0)
                    a: Float64[ndarray, "d"] = np.mean(seen, axis=0) - middle
                    b: Float64[ndarray, "d"] = mean[person, camera] - middle
                    scores.append(float(a @ b / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9)))
                passes = max((len(seen) for seen in cameras.values()), default=0)
                vote[body, person] = LOOK_WEIGHT * min(passes / LOOK_PASSES, 1.0) * float(np.mean(scores)) if scores else 0.0
        votes.append(np.clip(vote, -MAX_LOG_ODDS, MAX_LOG_ODDS))
    return votes


def _person_by_masks(part: Part, ids: Mapping[int, int]) -> list[int | None]:
    """Per body, the person whose id most of its masks have; None when that id is nobody's."""
    person_of: dict[int, int] = {i: person for person, i in ids.items()}
    count: list[Counter[int]] = [Counter(mask for body in track.values() for _, mask in body.members) for track in part.bodies]
    return [person_of.get(masks.most_common(1)[0][0]) if masks else None for masks in count]


def _believe(
    parts: Sequence[Part], n_people: int, looks: Sequence[LookSample]
) -> tuple[list[dict[Assignment, float]], list[Float64[ndarray, "_b p"]]]:
    """Probability of every assignment in every part, and what the looks alone say."""
    states: list[list[Assignment]] = [list(permutations(range(n_people), len(part.bodies))) for part in parts]
    vectors = _part_looks(parts, looks)
    anchor: int = max(range(len(parts)), key=lambda k: (len(parts[k].bodies), parts[k].last - parts[k].first))
    links: list[Float64[ndarray, "_b _a"]] = [_links(a, b) for a, b in pairwise(parts)]
    # A person who is in neither of two neighbouring parts says nothing; one who is in both must go on as the same body.
    moves: list[Float64[ndarray, "_s _t"]] = []
    for k, link in enumerate(links):
        table: Float64[ndarray, "_s _t"] = np.zeros((len(states[k]), len(states[k + 1])))
        for i, old in enumerate(states[k]):
            for j, new in enumerate(states[k + 1]):
                table[i, j] = sum(link[b, new.index(person)] for b, person in enumerate(old) if person in new)
        moves.append(table)
    names: list[Float64[ndarray, "_s"]] = [np.zeros(len(s)) for s in states]
    names[anchor] = np.array([0.0 if s == tuple(range(len(s))) else -1e3 for s in states[anchor]])  # the names are free: fix them once
    belief: list[dict[Assignment, float]] = _smooth(states, names, moves)
    votes: list[Float64[ndarray, "_b p"]] = []
    for _ in range(4):
        votes = _look_votes(vectors, belief, n_people)
        unary = [names[k] + np.array([sum(votes[k][b, p] for b, p in enumerate(s)) for s in states[k]]) for k in range(len(parts))]
        belief = _smooth(states, unary, moves)
    return belief, votes


def _smooth(
    states: list[list[Assignment]], unary: list[Float64[ndarray, "_s"]], moves: list[Float64[ndarray, "_s _t"]]
) -> list[dict[Assignment, float]]:
    """Forward-backward over the parts."""
    forward: list[Float64[ndarray, "_s"]] = [unary[0]]
    for k, table in enumerate(moves):
        forward.append(unary[k + 1] + np.logaddexp.reduce(forward[k][:, None] + table, axis=0))
    backward: list[Float64[ndarray, "_s"]] = [np.zeros(len(states[-1]))]
    for k in range(len(moves) - 1, -1, -1):
        backward.insert(0, np.logaddexp.reduce(moves[k] + (unary[k + 1] + backward[0])[None], axis=1))
    result: list[dict[Assignment, float]] = []
    for s, a, b in zip(states, forward, backward, strict=True):
        log_p: Float64[ndarray, "_s"] = a + b
        p: Float64[ndarray, "_s"] = np.exp(log_p - np.logaddexp.reduce(log_p))
        result.append(dict(zip(s, p.tolist(), strict=True)))
    return result


def look_again(frames: Frames, looks: Sequence[LookSample], *, people: int | None = None) -> SecondLook:
    """Decide who is who over a whole clip.

    Args:
        frames: The masks of every frame.
        looks: Appearance of detections that show one person alone.
        people: The number of people, if known.

    Returns:
        The masks to rename and the stretches to check.
    """
    keys: list[int] = list(range(0, len(frames), KEY_EVERY))
    bodies: list[list[Body]] = [bodies_on(frames[f]) for f in keys]
    parts: list[Part] = cut_into_parts(bodies)
    result = SecondLook()
    n_people: int = max((len(part.bodies) for part in parts), default=0)
    crowd: int = sum(len(here) > MAX_PEOPLE for here in bodies)
    result.crowded = crowd >= min(MIN_KEYS, max(len(keys), 1))
    if people is not None:
        n_people = min(n_people, people)
        for part in parts:
            part.bodies.sort(key=len, reverse=True)
            del part.bodies[people:]
    if result.crowded or n_people > MAX_PEOPLE:
        everybody: set[int] = {i for cameras in frames for views in cameras for i in views}
        result.doubts.append(Doubt(0, len(frames) - 1, tuple(sorted(everybody))))
        result.crowded = True
        return result
    if n_people < 2:
        return result
    belief, look_votes = _believe(parts, n_people, looks)
    best: list[tuple[Assignment, float]] = [max(b.items(), key=lambda item: item[1]) for b in belief]

    # The id of a person is the one most of its masks have, one to one.
    votes: Float64[ndarray, "p i"] = np.zeros((n_people, 256))
    for part, (assignment, _) in zip(parts, best, strict=True):
        for track, person in zip(part.bodies, assignment, strict=True):
            for body in track.values():
                for _, mask in body.members:
                    votes[person, mask] += 1.0
    ids: dict[int, int] = {int(p): int(i) for p, i in zip(*linear_sum_assignment(-votes), strict=True) if votes[p, i] > 0.0}
    known_people: tuple[int, ...] = tuple(sorted(ids.values()))

    named: dict[ViewKey, dict[int, int]] = defaultdict(dict)
    """Mask -> key frame -> person id."""
    unsure: set[int] = set()
    """Frames whose masks keep their ids."""
    clear: list[dict[ViewKey, int]] = []
    """Per part, the person of every mask on a body that is clearly somebody; empty when any body is not clear."""
    for part, (assignment, _), belief_here, look in zip(parts, best, belief, look_votes, strict=True):
        by_masks: list[int | None] = _person_by_masks(part, ids)
        sure: list[bool] = []
        for b, person in enumerate(assignment):
            probability: float = sum(p for other, p in belief_here.items() if other[b] == person)
            held: int | None = by_masks[b]
            agrees: bool = held is None or held == person or float(look[b, person] - look[b, held]) >= LOOK_NEEDED
            sure.append(person in ids and probability >= CLEAR and agrees)
        if not all(sure):  # who takes whose id is one question
            sure = [certain and (by_masks[b] in (None, assignment[b])) for b, certain in enumerate(sure)]
        found: dict[ViewKey, int] = {}
        for track, person, certain in zip(part.bodies, assignment, sure, strict=True):
            for key, body in track.items():
                stacked: Counter[int] = Counter(camera for camera, _ in body.members)
                for view in body.members:
                    # Somebody is missing here, so two masks on one body are two people in contact, not one with two ids.
                    if certain and (stacked[view[0]] == 1 or len(part.bodies) == n_people):
                        named[view][key] = found[view] = ids[person]
        clear.append(found if all(sure) else {})
        if not all(sure):
            first, last = keys[part.first], min(keys[part.last] + KEY_EVERY, len(frames)) - 1
            open_ids: tuple[int, ...] = tuple(sorted(ids[p] for p, certain in zip(assignment, sure, strict=True) if not certain and p in ids))
            result.doubts.append(Doubt(first, last, open_ids if len(open_ids) > 1 else known_people))  # nobody is exchanged alone
            unsure.update(range(first, last + 1))
    edges: list[tuple[int, int, bool]] = [(0, keys[parts[0].first] - 1, False), (keys[parts[-1].last] + KEY_EVERY, len(frames) - 1, False)]
    for before, after, old, new in zip(parts, parts[1:], clear, clear[1:], strict=False):
        same: bool = bool(old) and bool(new) and all(new.get(view, person) == person for view, person in old.items())
        kept: bool = same and _kept(frames, old, new, range(keys[before.last], keys[after.first]))
        edges.append((keys[before.last] + 1, keys[after.first] - 1, kept))
        if kept:
            for view, person in old.items():
                if new.get(view) == person:
                    named[view].update(dict.fromkeys(range(before.last + 1, after.first), person))
    for first, last, held_all_through in edges:
        if last >= first and not held_all_through:
            unsure.update(range(first, last + 1))
            if last - first >= KEY_EVERY:
                result.doubts.append(Doubt(first, last, known_people))
    for (camera, mask), known in named.items():
        for first, last, person in _runs(known):
            if person == mask:
                continue
            # A key frame speaks for the frames around it, the last one for all that follow.
            stop: int = len(frames) if last == len(keys) - 1 else last * KEY_EVERY + KEY_EVERY // 2 + 1
            for f in range(max(0, first * KEY_EVERY - KEY_EVERY // 2), stop):
                if mask in frames[f][camera] and f not in unsure:
                    result.names[f, camera, mask] = person
    result.doubts.sort(key=lambda doubt: doubt.first)
    return result


def _runs(known: Mapping[int, int]) -> list[tuple[int, int, int]]:
    """``(first, last, person)`` stretches of a mask's key frames.

    A stretch ends where the mask was not on a body for more than ``MAX_ABSENCE`` key frames: nothing is known about it there.
    One with fewer than ``MIN_KEYS`` key frames is a slip at a contact.
    """
    runs: list[list[int]] = []
    """``[first, last, person, key frames]``"""
    for key in sorted(known):
        if runs and runs[-1][2] == known[key] and key - runs[-1][1] <= MAX_ABSENCE:
            runs[-1][1] = key
            runs[-1][3] += 1
        else:
            runs.append([key, key, known[key], 1])
    joined: list[list[int]] = []
    for run in runs:
        if joined and joined[-1][2] == run[2] and run[0] - joined[-1][1] <= MAX_ABSENCE:
            joined[-1][1] = run[1]
            joined[-1][3] += run[3]
        elif run[3] >= MIN_KEYS:
            joined.append(run)
    # Two neighbouring stretches share the frames of a slip between them.
    for before, after in pairwise(joined):
        if after[0] - before[1] <= MAX_ABSENCE:
            middle: int = (before[1] + after[0]) // 2
            before[1], after[0] = middle, middle + 1
    return [(first, last, person) for first, last, person, _ in joined]


def _kept(frames: Frames, before: Mapping[ViewKey, int], after: Mapping[ViewKey, int], stretch: range) -> bool:
    """Every mask that is there before and after a contact is there all through it: nothing had to be found again."""
    if len(stretch) > SHORT_CONTACT:
        return False
    lasting: list[ViewKey] = [view for view in before if view in after]
    return len(lasting) >= max(len(before), len(after)) - 1 and all(mask in frames[f][camera] for f in stretch for camera, mask in lasting)
