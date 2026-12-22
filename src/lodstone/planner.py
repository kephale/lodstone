"""Deterministic camera-aware multiscale tile planning."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from itertools import combinations, product

import numpy as np

from .geometry import clamp_region_to_budget
from .model import Layout, Level, Plan, Pyramid, Region, Tile, TileKey, View


class Planner:
    """Choose visible tiles and their level-of-detail for a view."""

    def __init__(
        self,
        *,
        lod_bias: float = 1.0,
        progressive: bool = True,
        max_intermediate_levels: int | None = None,
        max_initial_voxel_footprint: float | None = None,
    ) -> None:
        if lod_bias <= 0:
            raise ValueError("lod_bias must be positive")
        if max_intermediate_levels is not None and (
            not isinstance(max_intermediate_levels, int)
            or isinstance(max_intermediate_levels, bool)
            or max_intermediate_levels < 0
        ):
            raise ValueError(
                "max_intermediate_levels must be a nonnegative integer or None"
            )
        if max_initial_voxel_footprint is not None and (
            not math.isfinite(max_initial_voxel_footprint)
            or max_initial_voxel_footprint <= 0
        ):
            raise ValueError(
                "max_initial_voxel_footprint must be positive and finite or None"
            )
        self.lod_bias = float(lod_bias)
        self.progressive = bool(progressive)
        self.max_intermediate_levels = max_intermediate_levels
        self.max_initial_voxel_footprint = max_initial_voxel_footprint

    def plan(
        self,
        pyramid: Pyramid,
        view: View,
        layout: Layout,
        *,
        available: frozenset[TileKey] = frozenset(),
        previous_target_level: int | None = None,
        lod_hysteresis: float = 0.0,
        invisible_tiles: frozenset[TileKey] = frozenset(),
        content_priority: Callable[[int, Region], float] | None = None,
    ) -> Plan:
        """Return an ordered, cache-aware plan for ``view``."""

        # Only pass tiles proven invisible for the current channel, time and
        # rendering configuration. Unknown content must remain eligible.
        self._validate(pyramid, view, layout)
        if not 0 <= lod_hysteresis < 1:
            raise ValueError("lod_hysteresis must be in [0, 1)")
        if previous_target_level is not None and not 0 <= previous_target_level < len(
            pyramid.levels
        ):
            raise ValueError("previous_target_level is outside the pyramid")
        target_level = self._select_level(
            pyramid,
            view,
            previous_target_level=previous_target_level,
            lod_hysteresis=lod_hysteresis,
        )
        context_level = len(pyramid.levels) - 1
        target_depth_weight = (
            None
            if layout.mixed_lod and target_level == context_level
            else layout.focus_depth_weight
        )
        target_depth = layout.focus_depth_target
        while target_level < len(pyramid.levels) - 1:
            target_tiles = self._tiles_for_level(
                pyramid,
                view,
                layout,
                target_level,
                phase=0,
                focus_depth_weight=target_depth_weight,
                focus_depth_target=target_depth,
                invisible_tiles=invisible_tiles,
                content_priority=content_priority,
            )
            if layout.memory_policy == "crop":
                if target_tiles:
                    break
            elif _tiles_nbytes(target_tiles, pyramid) <= layout.memory_limit:
                break
            target_level += 1
        target_depth_weight = (
            None
            if layout.mixed_lod and target_level == context_level
            else layout.focus_depth_weight
        )
        levels = self._levels(pyramid, view, target_level)
        if layout.mixed_lod and context_level not in levels:
            levels.insert(0, context_level)

        wanted: list[Tile] = []
        desired: list[Tile] = []
        retain: set[TileKey] = set()
        for phase, level_index in enumerate(levels):
            tiles = self._tiles_for_level(
                pyramid,
                view,
                layout,
                level_index,
                phase,
                invisible_tiles=invisible_tiles,
                content_priority=content_priority,
                focus_depth_weight=(
                    target_depth_weight if level_index == target_level else None
                ),
                focus_depth_target=(
                    target_depth if level_index == target_level else None
                ),
            )
            desired.extend(tiles)
            if level_index == target_level or (
                layout.mixed_lod and level_index == context_level
            ):
                retain.update(tile.key for tile in tiles)
            wanted.extend(tile for tile in tiles if tile.key not in available)

        wanted.sort(key=lambda tile: (tile.phase, tile.priority))
        desired.sort(key=lambda tile: (tile.phase, tile.priority))
        return Plan(
            tuple(wanted),
            frozenset(retain),
            target_level,
            tuple(desired),
        )

    def plan_region(
        self,
        pyramid: Pyramid,
        view: View,
        layout: Layout,
        *,
        target_level: int,
        target_region: Region,
        available: frozenset[TileKey] = frozenset(),
        fetch_intermediate: bool = True,
    ) -> Plan:
        """Plan a memory-bounded cuboid chosen by a renderer integration.

        This mode preserves a target's established viewport-region policy
        while moving multilevel mapping, native-grid enumeration, priorities,
        and cache filtering into Lodstone.
        """

        self._validate(pyramid, view, layout)
        if not 0 <= target_level < len(pyramid.levels):
            raise ValueError("target_level is outside the pyramid")
        if target_region.ndim != pyramid.ndim:
            raise ValueError("target region dimensionality does not match pyramid")

        levels = self._levels(pyramid, view, target_level)
        context_level = len(pyramid.levels) - 1
        if layout.mixed_lod and context_level not in levels:
            levels.insert(0, context_level)
        desired: list[Tile] = []
        wanted: list[Tile] = []
        retain: set[TileKey] = set()
        selection = tuple(-1 if value is None else int(value) for value in view.index)

        for phase, level_index in enumerate(levels):
            region = _map_region(
                target_region,
                pyramid.levels[target_level],
                pyramid.levels[level_index],
            )
            level = pyramid.levels[level_index]
            region = clamp_region_to_budget(
                region,
                level.shape,
                itemsize=level.dtype.itemsize,
                max_bytes=layout.memory_limit,
                max_axis_extent=layout.max_axis_extent,
            )
            tiles = _tiles_in_region(
                level,
                level_index,
                region,
                view,
                selection,
                phase,
                focus_depth_weight=(
                    layout.focus_depth_weight if level_index == target_level else None
                ),
                focus_depth_target=(
                    layout.focus_depth_target if level_index == target_level else None
                ),
            )
            desired.extend(tiles)
            if level_index == target_level or (
                layout.mixed_lod and level_index == context_level
            ):
                retain.update(tile.key for tile in tiles)
            if fetch_intermediate or level_index == target_level:
                wanted.extend(tile for tile in tiles if tile.key not in available)

        wanted.sort(key=lambda tile: (tile.phase, tile.priority))
        desired.sort(key=lambda tile: (tile.phase, tile.priority))
        return Plan(tuple(wanted), frozenset(retain), target_level, tuple(desired))

    def plan_overview(
        self,
        pyramid: Pyramid,
        view: View,
        *,
        level_index: int | None = None,
        memory_limit: int,
        available: frozenset[TileKey] = frozenset(),
    ) -> Plan:
        """Plan persistent whole-volume context at one coarse level.

        All displayed axes cover their complete extent. Hidden axes are
        restricted to the current transformed selection, keeping overview
        residency bounded for time series and channel stacks. An empty plan
        is returned when even that displayed volume exceeds ``memory_limit``.
        """

        if memory_limit <= 0:
            raise ValueError("memory_limit must be positive")
        level_index = len(pyramid.levels) - 1 if level_index is None else level_index
        if not 0 <= level_index < len(pyramid.levels):
            raise ValueError("level_index is outside the pyramid")
        self._validate(pyramid, view, Layout(memory_limit=memory_limit))
        level = pyramid.levels[level_index]
        level_selection = _selection_at_level(pyramid, view, level_index)
        start = [0] * level.ndim
        stop = list(level.shape)
        for axis, selected in enumerate(level_selection):
            if selected is not None:
                start[axis] = selected
                stop[axis] = selected + 1
        region = Region(tuple(start), tuple(stop))
        if region.size * level.dtype.itemsize > memory_limit:
            return Plan((), frozenset(), level_index, ())

        selection = tuple(-1 if value is None else int(value) for value in view.index)
        tiles = _tiles_in_region(
            level,
            level_index,
            region,
            view,
            selection,
            phase=0,
        )
        tiles.sort(key=lambda tile: tile.priority)
        wanted = tuple(tile for tile in tiles if tile.key not in available)
        return Plan(
            wanted, frozenset(tile.key for tile in tiles), level_index, tuple(tiles)
        )

    def _validate(self, pyramid: Pyramid, view: View, layout: Layout) -> None:
        if len(view.index) != pyramid.ndim:
            raise ValueError("view index dimensionality does not match the pyramid")
        for axis, value in enumerate(view.index):
            if value is not None and not 0 <= value < pyramid.levels[0].shape[axis]:
                raise ValueError(f"index {value} is outside axis {axis}")
        shapes = [layout.block_shape, *(layout.level_block_shapes or ())]
        for shape in shapes:
            if shape is not None and len(shape) not in (
                len(view.displayed_axes),
                pyramid.ndim,
            ):
                raise ValueError(
                    "block_shape must match displayed or complete data dimensionality"
                )

    def _select_level(
        self,
        pyramid: Pyramid,
        view: View,
        *,
        previous_target_level: int | None = None,
        lod_hysteresis: float = 0.0,
    ) -> int:
        selected = self._select_level_at_threshold(pyramid, view, self.lod_bias)
        if (
            previous_target_level is None
            or selected == previous_target_level
            or lod_hysteresis == 0
        ):
            return selected
        factor = (
            1 + lod_hysteresis
            if selected < previous_target_level
            else 1 - lod_hysteresis
        )
        return self._select_level_at_threshold(pyramid, view, self.lod_bias * factor)

    @staticmethod
    def _select_level_at_threshold(
        pyramid: Pyramid, view: View, threshold: float
    ) -> int:
        selected = 0
        for index, level in enumerate(pyramid.levels):
            footprint = _voxel_footprint_px(level.voxel_to_world, level.shape, view)
            if footprint <= threshold:
                selected = index
            else:
                break
        return selected

    def _levels(self, pyramid: Pyramid, view: View, target_level: int) -> list[int]:
        if not self.progressive:
            return [target_level]
        coarsest = len(pyramid.levels) - 1
        footprint_limit = self.max_initial_voxel_footprint
        if footprint_limit is not None:
            coarsest = target_level
            for index in range(target_level + 1, len(pyramid.levels)):
                footprint = _voxel_footprint_px(
                    pyramid.levels[index].voxel_to_world,
                    pyramid.levels[index].shape,
                    view,
                )
                if footprint <= footprint_limit:
                    coarsest = index
        levels = list(range(coarsest, target_level - 1, -1))
        limit = self.max_intermediate_levels
        if limit is None or len(levels) <= limit + 2:
            return levels
        return [coarsest, *levels[-(limit + 1) :]]

    def _tiles_for_level(
        self,
        pyramid: Pyramid,
        view: View,
        layout: Layout,
        level_index: int,
        phase: int,
        *,
        focus_depth_weight: float | None = None,
        focus_depth_target: float | None = None,
        invisible_tiles: frozenset[TileKey] = frozenset(),
        content_priority: Callable[[int, Region], float] | None = None,
    ) -> list[Tile]:
        level = pyramid.levels[level_index]
        grids = _display_grid(layout, level, view.displayed_axes, level_index)
        selection = tuple(-1 if value is None else int(value) for value in view.index)
        level_selection = _selection_at_level(pyramid, view, level_index)
        result: list[Tile] = []
        for grid_cell in _visible_grid_cells(
            level.voxel_to_world, grids, level_selection, view
        ):
            grid_index = tuple(cell[0] for cell in grid_cell)
            start = []
            stop = []
            display_i = 0
            for axis, selected in enumerate(level_selection):
                if selected is None:
                    _index, cell_start, cell_stop = grid_cell[display_i]
                    start.append(cell_start)
                    stop.append(cell_stop)
                    display_i += 1
                else:
                    start.append(selected)
                    stop.append(selected + 1)

            region = Region(tuple(start), tuple(stop))
            projected = _project_region(level.voxel_to_world, region, view)
            if not projected.visible:
                continue
            key = TileKey(level_index, tuple(grid_index), selection)
            if key in invisible_tiles:
                continue
            result.append(
                Tile(
                    key,
                    region,
                    _visual_priority(
                        projected,
                        view,
                        focus_depth_weight,
                        focus_depth_target,
                    ),
                    phase,
                )
            )

        if content_priority is not None and result:
            ordered = sorted(
                result, key=lambda tile: (tile.priority, tile.key.grid_index)
            )
            # Normalize geometry rank before combining with a bounded signal bonus.
            # A weight of one can promote a bright interior tile above dark foreground.
            result = []
            for rank, tile in enumerate(ordered):
                bonus = float(content_priority(level_index, tile.region))
                if not math.isfinite(bonus) or bonus < 0:
                    raise ValueError("content priority must be finite and nonnegative")
                result.append(replace(tile, priority=rank / len(ordered) - bonus))

        if layout.memory_policy == "crop":
            if layout.kind != "dense":
                selected = []
                remaining = layout.memory_limit
                for tile in sorted(
                    result, key=lambda tile: (tile.priority, tile.key.grid_index)
                ):
                    cost = tile.region.size * level.dtype.itemsize
                    if cost <= remaining:
                        selected.append(tile)
                        remaining -= cost
                return selected
            return _crop_dense_tiles(
                result,
                level,
                layout.memory_limit,
                view=view,
                focus_depth_weight=focus_depth_weight,
            )
        return result


def merge_plans(primary: Plan, *prefixes: Plan) -> Plan:
    """Merge persistent prerequisite plans ahead of a primary view plan.

    Tile identity is de-duplicated while preserving first occurrence order.
    The primary target level remains authoritative and all retained keys are
    carried into the combined plan.
    """

    def unique(tiles):
        seen: set[TileKey] = set()
        result = []
        for tile in tiles:
            if tile.key not in seen:
                seen.add(tile.key)
                result.append(tile)
        return tuple(result)

    ordered = (*prefixes, primary)
    wanted = unique(tile for plan in ordered for tile in plan.wanted)
    desired = unique(tile for plan in ordered for tile in plan.desired)
    retain = frozenset(key for plan in ordered for key in plan.retain)
    return Plan(wanted, retain, primary.target_level, desired)


def available_tile_keys(
    pyramid: Pyramid,
    view: View,
    chunk_bounds: Mapping[int, Collection[tuple[tuple[int, int], ...]]],
) -> frozenset[TileKey]:
    """Translate resident native chunk bounds into logical display keys."""

    selection = tuple(-1 if value is None else int(value) for value in view.index)
    keys = set()
    for level_index, chunks in chunk_bounds.items():
        level = pyramid.levels[level_index]
        for chunk in chunks:
            starts = tuple(start for start, _stop in chunk)
            grid_index = tuple(
                level.chunk_index(axis, starts[axis]) for axis in view.displayed_axes
            )
            keys.add(TileKey(level_index, grid_index, selection))
    return frozenset(keys)


def plan_from_slices(
    pyramid: Pyramid,
    view: View,
    stages: Sequence[tuple[int, Sequence[tuple[slice, ...]]]],
    *,
    target_level: int,
    available: frozenset[TileKey] = frozenset(),
    fetch_levels: Collection[int] | None = None,
) -> Plan:
    """Build an exact compatibility plan from renderer-supplied slice queues."""

    selection = tuple(-1 if value is None else int(value) for value in view.index)
    desired = []
    wanted = []
    retain = set()
    for phase, (level_index, queue) in enumerate(stages):
        level = pyramid.levels[level_index]
        for priority, key in enumerate(queue):
            region = Region(
                tuple(int(item.start) for item in key),
                tuple(int(item.stop) for item in key),
            )
            grid_index = tuple(
                level.chunk_index(axis, region.start[axis])
                for axis in view.displayed_axes
            )
            tile = Tile(
                TileKey(level_index, grid_index, selection),
                region,
                float(priority),
                phase,
            )
            desired.append(tile)
            if level_index == target_level:
                retain.add(tile.key)
            if tile.key not in available and (
                fetch_levels is None or level_index in fetch_levels
            ):
                wanted.append(tile)
    return Plan(tuple(wanted), frozenset(retain), target_level, tuple(desired))


def _display_grid(
    layout: Layout,
    level: Level,
    displayed_axes: tuple[int, ...],
    level_index: int | None = None,
) -> list[list[tuple[int, int, int]]]:
    """Return ``(index, start, stop)`` cells for each displayed axis."""

    if _layout_block_shape(layout, level_index) is None:
        result = []
        for axis in displayed_axes:
            cells = []
            start = 0
            for index, size in enumerate(level.chunk_sizes(axis)):
                cells.append((index, start, start + size))
                start += size
            result.append(cells)
        return result

    block = _display_block_shape(layout, level.chunks, displayed_axes, level_index)
    return [
        [
            (index, index * block[i], min((index + 1) * block[i], level.shape[axis]))
            for index in range(math.ceil(level.shape[axis] / block[i]))
        ]
        for i, axis in enumerate(displayed_axes)
    ]


def _layout_block_shape(
    layout: Layout, level_index: int | None
) -> tuple[int, ...] | None:
    shapes = layout.level_block_shapes
    if shapes is not None and level_index is not None and level_index < len(shapes):
        shape = shapes[level_index]
        if shape is not None:
            return shape
    return layout.block_shape


def _display_block_shape(
    layout: Layout,
    native_chunks: tuple[int, ...],
    displayed_axes: tuple[int, ...],
    level_index: int | None = None,
) -> tuple[int, ...]:
    shape = _layout_block_shape(layout, level_index)
    if shape is None:
        return tuple(native_chunks[axis] for axis in displayed_axes)
    if len(shape) == len(displayed_axes):
        return shape
    return tuple(shape[axis] for axis in displayed_axes)


def _tiles_nbytes(tiles: list[Tile], pyramid: Pyramid) -> int:
    return sum(
        tile.region.size * pyramid.levels[tile.level].dtype.itemsize for tile in tiles
    )


def _selection_at_level(
    pyramid: Pyramid, view: View, level_index: int
) -> tuple[int | None, ...]:
    """Map finest-level hidden-axis indices through the level transforms."""

    if level_index == 0:
        return view.index
    finest = pyramid.levels[0]
    level = pyramid.levels[level_index]
    point = np.asarray(
        [0.0 if value is None else float(value) for value in view.index] + [1.0]
    )
    world = finest.voxel_to_world @ point
    level_point = np.linalg.solve(level.voxel_to_world, world)[:-1]
    result: list[int | None] = []
    for axis, value in enumerate(view.index):
        if value is None:
            result.append(None)
        else:
            mapped = math.floor(float(level_point[axis]) + 0.5)
            result.append(min(max(mapped, 0), level.shape[axis] - 1))
    return tuple(result)


def _map_region(region: Region, source: Level, destination: Level) -> Region:
    """Map a half-open source-level region into destination coordinates."""

    corners = np.asarray(list(product(*zip(region.start, region.stop, strict=True))))
    homogeneous = np.concatenate(
        [corners, np.ones((len(corners), 1), dtype=np.float64)],
        axis=1,
    )
    world = (source.voxel_to_world @ homogeneous.T).T
    mapped = np.linalg.solve(destination.voxel_to_world, world.T).T[:, :-1]
    start = np.floor(np.min(mapped, axis=0)).astype(np.int64)
    stop = np.ceil(np.max(mapped, axis=0)).astype(np.int64)
    start = np.clip(start, 0, destination.shape)
    stop = np.clip(stop, start, destination.shape)
    return Region(
        tuple(int(value) for value in start),
        tuple(int(value) for value in stop),
    )


def _tiles_in_region(
    level: Level,
    level_index: int,
    region: Region,
    view: View,
    selection: tuple[int, ...],
    phase: int,
    *,
    focus_depth_weight: float | None = None,
    focus_depth_target: float | None = None,
) -> list[Tile]:
    per_axis = []
    for axis in range(level.ndim):
        if region.stop[axis] <= region.start[axis]:
            return []
        first = level.chunk_index(axis, region.start[axis])
        last = level.chunk_index(axis, region.stop[axis] - 1)
        per_axis.append(range(first, last + 1))

    grid_indices = list(product(*per_axis))
    regions = []
    for grid_index in grid_indices:
        bounds = tuple(
            level.chunk_bounds(axis, index) for axis, index in enumerate(grid_index)
        )
        regions.append(
            Region(
                tuple(start for start, _stop in bounds),
                tuple(stop for _start, stop in bounds),
            )
        )
    projections = _project_regions(level.voxel_to_world, regions, view)

    tiles = []
    for grid_index, tile_region, projection in zip(
        grid_indices, regions, projections, strict=True
    ):
        displayed_grid = tuple(grid_index[axis] for axis in view.displayed_axes)
        key = TileKey(level_index, displayed_grid, selection)
        tiles.append(
            Tile(
                key,
                tile_region,
                _visual_priority(
                    projection,
                    view,
                    focus_depth_weight,
                    focus_depth_target,
                ),
                phase,
            )
        )
    return tiles


def _crop_dense_tiles(
    tiles: Sequence[Tile],
    level: Level,
    memory_limit: int,
    *,
    view: View,
    focus_depth_weight: float | None,
) -> list[Tile]:
    """Select a priority-ordered focus window whose dense bounds fit memory."""

    selected: list[Tile] = []
    start: tuple[int, ...] | None = None
    stop: tuple[int, ...] | None = None
    priority = lambda item: (item.priority, item.key.grid_index)

    for tile in sorted(tiles, key=priority):
        candidate_start = (
            tile.region.start
            if start is None
            else tuple(min(a, b) for a, b in zip(start, tile.region.start, strict=True))
        )
        candidate_stop = (
            tile.region.stop
            if stop is None
            else tuple(max(a, b) for a, b in zip(stop, tile.region.stop, strict=True))
        )
        size = math.prod(
            upper - lower
            for lower, upper in zip(candidate_start, candidate_stop, strict=True)
        )
        if size * level.dtype.itemsize > memory_limit:
            continue
        selected.append(tile)
        start, stop = candidate_start, candidate_stop
    return selected


def _visual_priority(
    projection: _Projection,
    view: View,
    focus_depth_weight: float | None,
    focus_depth_target: float | None,
) -> float:
    if focus_depth_weight is None or len(view.displayed_axes) != 3:
        return projection.priority
    # Work in perceptual NDC units.  Euclidean screen distance grows linearly
    # from the nearest edge of the block to the crosshair, while depth is
    # normalized from near=0 to far=1.  A large depth weight fills near canvas
    # planes first; a small nonzero weight builds a central column through the
    # volume.  Use this score for both crop selection and delivery ordering.
    screen_distance = math.sqrt(max(0.0, projection.center_distance))
    normalized_depth = min(1.0, max(0.0, (projection.depth + 1.0) / 2.0))
    depth_distance = (
        normalized_depth
        if focus_depth_target is None
        else abs(normalized_depth - focus_depth_target)
    )
    return screen_distance + focus_depth_weight * depth_distance


def _local_world(
    matrix: np.ndarray, data_points: np.ndarray, displayed_axes: tuple[int, ...]
) -> np.ndarray:
    homogeneous = np.concatenate(
        [data_points, np.ones((len(data_points), 1), dtype=np.float64)], axis=1
    )
    world = (matrix @ homogeneous.T).T[:, :-1]
    local = np.zeros((len(data_points), 3), dtype=np.float64)
    for local_axis, data_axis in enumerate(displayed_axes):
        local[:, local_axis] = world[:, data_axis]
    return local


def _clip_homogeneous(points: np.ndarray, view: View) -> np.ndarray:
    homogeneous = np.concatenate(
        [points, np.ones((len(points), 1), dtype=np.float64)], axis=1
    )
    return (view.world_to_clip @ homogeneous.T).T


def _outside_frustum(clip: np.ndarray) -> np.ndarray:
    """Whether all corners lie beyond one frustum plane, per corner set.

    ``clip`` holds homogeneous clip coordinates shaped ``(..., corners, 4)``.
    Testing planes before the perspective divide stays correct for corners
    behind the camera, whose divided coordinates are mirrored back onto the
    screen.
    """

    x, y, z, w = (clip[..., axis] for axis in range(4))
    planes = (x - w, -x - w, y - w, -y - w, z - w, -z - w)
    return np.any([np.all(plane > 0.0, axis=-1) for plane in planes], axis=0)


def _in_front_ndc(clip: np.ndarray) -> np.ndarray:
    """Normalized device coordinates of a corner set's part before the near plane.

    Corners behind the near plane are replaced by the near-plane crossings of
    the segments joining them to corners in front, which bound the visible
    part of the convex hull.
    """

    near = clip[:, 2] + clip[:, 3]
    front = near >= 0.0
    if front.all():
        kept = clip
    else:
        points = [clip[front]]
        for first, second in combinations(range(len(clip)), 2):
            if (near[first] >= 0.0) != (near[second] >= 0.0):
                amount = near[first] / (near[first] - near[second])
                points.append(
                    (clip[first] + amount * (clip[second] - clip[first]))[None]
                )
        kept = np.concatenate(points, axis=0)
    w = kept[:, 3]
    safe = np.where(np.abs(w) < 1e-12, np.nan, w)
    ndc = kept[:, :3] / safe[:, None]
    return ndc[np.all(np.isfinite(ndc), axis=1)]


def _clip_points(points: np.ndarray, view: View) -> np.ndarray:
    homogeneous = np.concatenate(
        [points, np.ones((len(points), 1), dtype=np.float64)], axis=1
    )
    clip = (view.world_to_clip @ homogeneous.T).T
    w = clip[:, 3]
    safe = np.where(np.abs(w) < 1e-12, np.nan, w)
    return clip[:, :3] / safe[:, None]


def _distance_to_projected_hull(points: np.ndarray) -> float:
    """Return squared screen-center distance to a 2-D convex point hull."""

    unique = sorted({(float(point[0]), float(point[1])) for point in points})
    if len(unique) == 1:
        return unique[0][0] ** 2 + unique[0][1] ** 2

    def cross(origin, first, second) -> float:
        return (first[0] - origin[0]) * (second[1] - origin[1]) - (
            first[1] - origin[1]
        ) * (second[0] - origin[0])

    lower = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    hull = lower[:-1] + upper[:-1]
    if len(hull) >= 3 and all(
        cross(start, stop, (0.0, 0.0)) >= -1e-12
        for start, stop in zip(hull, (*hull[1:], hull[0]), strict=True)
    ):
        return 0.0

    distance = math.inf
    for start, stop in zip(hull, (*hull[1:], hull[0]), strict=True):
        a = np.asarray(start)
        edge = np.asarray(stop) - a
        length_squared = float(np.dot(edge, edge))
        amount = (
            0.0
            if length_squared == 0
            else min(1.0, max(0.0, -float(np.dot(a, edge)) / length_squared))
        )
        nearest = a + amount * edge
        distance = min(distance, float(np.dot(nearest, nearest)))
    return distance


def _voxel_footprint_px(
    matrix: np.ndarray, shape: tuple[int, ...], view: View
) -> float:
    samples = _view_samples(matrix, shape, view)
    scale = np.asarray(view.viewport, dtype=np.float64) / 2.0
    lengths = []
    for sample in samples:
        points = [sample]
        for axis in view.displayed_axes:
            point = sample.copy()
            point[axis] += 1.0
            points.append(point)
        local = _local_world(matrix, np.asarray(points), view.displayed_axes)
        clip = _clip_points(local, view)
        if not np.all(np.isfinite(clip)):
            continue
        origin = clip[0, :2] * scale
        lengths.extend(np.linalg.norm(point[:2] * scale - origin) for point in clip[1:])
    return float(max(lengths, default=math.inf))


def _view_samples(
    matrix: np.ndarray, shape: tuple[int, ...], view: View
) -> list[np.ndarray]:
    """Sample the visible data depth at the center and viewport corners.

    A perspective camera can magnify a voxel near the viewer several times
    more than one at the data-set center.  Sampling the center ray and four
    frustum-corner rays keeps level selection tied to visible pixel demand
    without enumerating the chunk grid.
    """

    displayed = view.displayed_axes
    fixed = (np.asarray(shape, dtype=np.float64) - 1.0) / 2.0
    # Construct the affine map from displayed data coordinates to Lodstone's
    # three camera-local world coordinates while holding hidden axes fixed.
    origin_data = fixed.copy()
    origin_data[list(displayed)] = 0.0
    points = [origin_data]
    for axis in displayed:
        point = origin_data.copy()
        point[axis] = 1.0
        points.append(point)
    local = _local_world(matrix, np.asarray(points), displayed)
    data_to_local = np.eye(4, dtype=np.float64)
    data_to_local[:3, :] = 0.0
    data_to_local[:3, 3] = local[0]
    for local_axis in range(len(displayed)):
        data_to_local[:3, local_axis] = local[local_axis + 1] - local[0]
    data_to_clip = view.world_to_clip @ data_to_local

    ndc_points = ((0.0, 0.0), (-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0))
    samples: list[np.ndarray] = []
    if len(displayed) == 2:
        homography = data_to_clip[np.ix_((0, 1, 3), (0, 1, 3))]
        try:
            inverse = np.linalg.inv(homography)
        except np.linalg.LinAlgError:
            return [fixed]
        for x, y in ndc_points:
            data_h = inverse @ np.asarray((x, y, 1.0))
            if abs(data_h[2]) < 1e-12:
                continue
            coordinates = data_h[:2] / data_h[2]
            if all(
                0.0 <= value <= shape[axis]
                for value, axis in zip(coordinates, displayed, strict=True)
            ):
                point = fixed.copy()
                point[list(displayed)] = coordinates
                samples.append(point)
    else:
        try:
            inverse = np.linalg.inv(data_to_clip)
        except np.linalg.LinAlgError:
            return [fixed]
        bounds = np.asarray([shape[axis] for axis in displayed], dtype=np.float64)
        for x, y in ndc_points:
            endpoints = []
            for depth in (-1.0, 1.0):
                data_h = inverse @ np.asarray((x, y, depth, 1.0))
                if abs(data_h[3]) < 1e-12:
                    break
                endpoints.append(data_h[:3] / data_h[3])
            if len(endpoints) != 2:
                continue
            segment = np.asarray(endpoints)
            direction = segment[1] - segment[0]
            lower, upper = 0.0, 1.0
            for axis in range(3):
                if abs(direction[axis]) < 1e-12:
                    if not 0.0 <= segment[0, axis] <= bounds[axis]:
                        lower, upper = 1.0, 0.0
                        break
                    continue
                first = (0.0 - segment[0, axis]) / direction[axis]
                last = (bounds[axis] - segment[0, axis]) / direction[axis]
                lower = max(lower, min(first, last))
                upper = min(upper, max(first, last))
            if lower > upper:
                continue
            for amount in (lower, (lower + upper) / 2.0, upper):
                point = fixed.copy()
                point[list(displayed)] = segment[0] + amount * direction
                samples.append(point)
    return samples or [fixed]


class _Projection:
    __slots__ = ("center_distance", "depth", "priority", "visible")

    def __init__(
        self,
        visible: bool,
        priority: float,
        *,
        center_distance: float = math.inf,
        depth: float = math.inf,
    ) -> None:
        self.visible = visible
        self.priority = priority
        self.center_distance = center_distance
        self.depth = depth


_VISIBILITY_BATCH_CELLS = 65_536
# Widen the batched test slightly so cells within rounding of the clip
# boundary still reach the exact per-region projection, which decides.
_VISIBILITY_SLACK = 1e-9


def _visible_grid_cells(
    matrix: np.ndarray,
    grids: Sequence[Sequence[tuple[int, int, int]]],
    level_selection: Sequence[int | None],
    view: View,
):
    """Yield the grid cells of a level that may be visible, in product order.

    Planning used to project every cell of the target level one at a time.
    On deep pyramids the finest levels have millions of cells (1.4 million
    64x128x128 blocks for a 1.4 TB image), which took over a minute even
    though a zoomed view sees a few hundred. This applies the same clip-space
    visibility rule as ``_projection_from_clip`` to whole batches in numpy and
    yields only cells that pass, in the order ``itertools.product`` would.
    """

    counts = [len(cells) for cells in grids]
    total = math.prod(counts)
    if total == 0:
        return
    tables = [np.asarray(cells, dtype=np.int64).reshape(-1, 3) for cells in grids]
    free_axes = [
        axis for axis, selected in enumerate(level_selection) if selected is None
    ]
    displayed = view.displayed_axes
    corners = list(product((0, 1), repeat=len(displayed)))
    ndim = len(level_selection)
    for batch_start in range(0, total, _VISIBILITY_BATCH_CELLS):
        flat = np.arange(batch_start, min(total, batch_start + _VISIBILITY_BATCH_CELLS))
        indices = np.unravel_index(flat, counts)
        starts = np.empty((len(flat), ndim), dtype=np.float64)
        stops = np.empty((len(flat), ndim), dtype=np.float64)
        for axis, selected in enumerate(level_selection):
            if selected is not None:
                starts[:, axis] = selected
                stops[:, axis] = selected + 1
        for display_i, axis in enumerate(free_axes):
            starts[:, axis] = tables[display_i][indices[display_i], 1]
            stops[:, axis] = tables[display_i][indices[display_i], 2]
        centers = (starts + stops) / 2.0
        points = np.repeat(centers[:, None, :], len(corners), axis=1)
        for corner_index, corner in enumerate(corners):
            for local_axis, data_axis in enumerate(displayed):
                source = stops if corner[local_axis] else starts
                points[:, corner_index, data_axis] = source[:, data_axis]
        local = _local_world(matrix, points.reshape(-1, ndim), displayed)
        clip = _clip_homogeneous(local, view).reshape(len(flat), len(corners), 4)
        # Widen by the slack so cells on the boundary still reach the exact
        # per-region projection, which decides. Adding to w unconditionally
        # widens the frustum even for behind-camera corners with w <= 0.
        widened = clip.copy()
        widened[..., 3] += _VISIBILITY_SLACK * (np.abs(widened[..., 3]) + 1.0)
        finite = np.all(np.isfinite(clip), axis=(1, 2))
        maybe = finite & ~_outside_frustum(widened)
        for position in np.flatnonzero(maybe):
            yield tuple(
                grids[display_i][int(indices[display_i][position])]
                for display_i in range(len(grids))
            )


def _project_region(matrix: np.ndarray, region: Region, view: View) -> _Projection:
    return _project_regions(matrix, [region], view)[0]


def _project_regions(
    matrix: np.ndarray, regions: Sequence[Region], view: View
) -> list[_Projection]:
    """Project many regions' displayed corners with one matrix product.

    Planning a 3D view projects every chunk of the plan; per-region numpy
    calls on eight corners made that overhead-bound (about 0.1 ms per chunk,
    hundreds of milliseconds per plan on the viewer's thread).
    """
    if not regions:
        return []
    displayed = view.displayed_axes
    starts = np.asarray([region.start for region in regions], dtype=np.float64)
    stops = np.asarray([region.stop for region in regions], dtype=np.float64)
    centers = (starts + stops) / 2.0
    # Corners in the order itertools.product yields them, per region.
    corners = list(product((0, 1), repeat=len(displayed)))
    points = np.repeat(centers[:, None, :], len(corners), axis=1)
    for corner_index, corner in enumerate(corners):
        for local_axis, data_axis in enumerate(displayed):
            source = stops if corner[local_axis] else starts
            points[:, corner_index, data_axis] = source[:, data_axis]
    flat = points.reshape(-1, points.shape[-1])
    local = _local_world(matrix, flat, displayed)
    clip = _clip_homogeneous(local, view).reshape(len(regions), len(corners), 4)
    outside = _outside_frustum(clip)
    return [
        _projection_from_clip(region_clip, view, bool(region_outside))
        for region_clip, region_outside in zip(clip, outside, strict=True)
    ]


def _projection_from_clip(
    homogeneous: np.ndarray, view: View, outside: bool
) -> _Projection:
    if not np.all(np.isfinite(homogeneous)):
        return _Projection(False, math.inf)
    # Rank by the part in front of the near plane only: dividing corners
    # behind the camera mirrors them onto the screen, which once made blocks
    # behind the viewer of a tilted, zoomed plane look central and visible.
    clip = _in_front_ndc(homogeneous)
    if not len(clip):
        return _Projection(False, math.inf)
    visible = not outside
    # Distance to the projected hull, rather than distance to its mean,
    # makes a block containing the crosshair unambiguously central.  The old
    # centroid metric could prefer a small neighbouring block over a large
    # block through the actual center ray on rectilinear chunk grids.
    center_distance = _distance_to_projected_hull(clip[:, :2])
    centroid = np.mean(clip[:, :2], axis=0)
    centroid_distance = float(np.dot(centroid, centroid))
    if len(view.displayed_axes) == 3:
        # OpenGL NDC depth runs near-to-far from -1 to +1. Depth dominates
        # the center-distance tie breaker, yielding front-to-back delivery
        # while keeping chunks on a similar plane center-first.
        depth = float(np.min(clip[:, 2]))
        priority = depth * 1_000_000.0 + center_distance + centroid_distance * 1e-6
    else:
        depth = 0.0
        priority = center_distance + centroid_distance * 1e-6
    return _Projection(
        visible,
        priority,
        center_distance=center_distance,
        depth=depth,
    )
