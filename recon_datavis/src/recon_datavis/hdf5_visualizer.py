import fcntl
import hashlib
import json
import math
import os
import multiprocessing as mp

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image, ImageDraw
from tqdm import tqdm

from recon_datavis import pyblit
from recon_datavis.gps.plotter import GPSPlotter
from recon_datavis.utils import Getch, bytes2im


def _process_hdf5(args):
    hdf5_fname, output_dir, gps_kwargs, arrow_length, crop_m = args
    try:
        viz = HDF5Visualizer([hdf5_fname], gps_kwargs=gps_kwargs)
        viz._curr_hdf5_idx = 0
        viz._load_hdf5()
        hdf5_id = os.path.splitext(os.path.basename(hdf5_fname))[0]
        viz._run_current_hdf5(output_dir, hdf5_id, arrow_length=arrow_length, crop_m=crop_m)
        viz.close()
    except Exception as exc:
        print("Failed to process HDF5:", hdf5_fname, "error:", exc)


class HDF5Visualizer(object):

    def __init__(self, hdf5_fnames, gps_kwargs=None, map_cache_dir=None):
        self._hdf5_fnames = hdf5_fnames
        self._gps_kwargs = gps_kwargs or {}
        if map_cache_dir is None:
            map_cache_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..", "map_cache")
            )
        self._map_cache_dir = map_cache_dir
        self._map_index_path = os.path.join(self._map_cache_dir, "index.jsonl")
        os.makedirs(self._map_cache_dir, exist_ok=True)

        self._curr_hdf5_idx = 0
        self._prev_hdf5_idx = -1
        self._curr_hdf5_timestep = 0
        self._curr_hdf5 = None
        self._curr_hdf5_len = None
        self._curr_hdf5_name = None
        self._warned_outside = False
        self._map_cache = []
        self._load_hdf5()

        self._setup_visualization()

    def _setup_visualization(self):
        self._f, axes = plt.subplots(2, 4, figsize=(20, 10))
        ((ax_rgb_left, ax_rgb_right, ax_thermal, ax_lidar),
         (self._ax_gpscompass, ax_coll, ax_imu, ax_speedsteer)) = axes
        self._plot_is_showing = False

        self._pyblit_rgb_left = pyblit.Imshow(ax_rgb_left)
        self._pyblit_rgb_left_ax = pyblit.Axis(ax_rgb_left, [self._pyblit_rgb_left])

        self._pyblit_rgb_right = pyblit.Imshow(ax_rgb_right)
        self._pyblit_rgb_right_illuminance = pyblit.Text(ax_rgb_right)
        self._pyblit_rgb_right_ax = pyblit.Axis(ax_rgb_right, [self._pyblit_rgb_right, self._pyblit_rgb_right_illuminance])

        self._pyblit_thermal = pyblit.Imshow(ax_thermal)
        self._pyblit_thermal_text = pyblit.Text(ax_thermal)
        self._pyblit_thermal_ax = pyblit.Axis(ax_thermal, [self._pyblit_thermal, self._pyblit_thermal_text])

        self._pyblit_lidar = pyblit.Scatter(ax_lidar)
        self._pyblit_lidar_ax = pyblit.Axis(ax_lidar, [self._pyblit_lidar])

        gps_kwargs = dict(self._gps_kwargs)
        if "google_maps_api_key" not in gps_kwargs:
            api_key_path = os.path.expanduser('~/projects/dfot/MAPS_API_KEY')
            if os.path.exists(api_key_path):
                with open(api_key_path, 'r') as f:
                    gps_kwargs["google_maps_api_key"] = f.read().strip()
        self._gps_plotter = GPSPlotter(**gps_kwargs)

        self._pyblit_coll = pyblit.Bar(ax_coll)
        self._pyblit_coll_ax = pyblit.Axis(ax_coll, [self._pyblit_coll])

        self._pyblit_imu = pyblit.Bar(ax_imu)
        self._pyblit_imu_jackal = pyblit.Bar(ax_imu)
        self._pyblit_imu_ax = pyblit.Axis(ax_imu, [self._pyblit_imu, self._pyblit_imu_jackal])

        self._pyblit_speedsteer_commanded_linvel = pyblit.Line(ax_speedsteer)
        self._pyblit_speedsteer_commanded_angvel = pyblit.Line(ax_speedsteer)
        self._pyblit_speedsteer_actual_linvel = pyblit.Line(ax_speedsteer)
        self._pyblit_speedsteer_actual_angvel = pyblit.Line(ax_speedsteer)
        self._pyblit_speedsteer_legend = pyblit.Legend(ax_speedsteer)
        self._pyblit_speedsteer_ax = pyblit.Axis(ax_speedsteer,
                                                 [self._pyblit_speedsteer_commanded_linvel,
                                                  self._pyblit_speedsteer_commanded_angvel,
                                                  self._pyblit_speedsteer_actual_linvel,
                                                  self._pyblit_speedsteer_actual_angvel,
                                                  self._pyblit_speedsteer_legend])

    def close(self):
        if getattr(self, "_f", None) is not None:
            plt.close(self._f)
            self._f = None

    def _ensure_satellite_image(self):
        GPSPlotter(**self._gps_kwargs)

    def _draw_marker(self, map_img, x1, y1, x2=None, y2=None, radius=4, line_width=2):
        scale = 4
        w, h = map_img.size
        overlay = Image.new("RGBA", (w * scale, h * scale), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        sx1, sy1 = x1 * scale, y1 * scale
        if x2 is not None and y2 is not None:
            sx2, sy2 = x2 * scale, y2 * scale
            draw.line((sx1, sy1, sx2, sy2), fill=(255, 0, 0, 255), width=line_width * scale)
        r = radius * scale
        draw.ellipse((sx1 - r, sy1 - r, sx1 + r, sy1 + r), fill=(255, 0, 0, 255))
        overlay = overlay.resize((w, h), resample=Image.LANCZOS)
        base = map_img.convert("RGBA")
        base.alpha_composite(overlay)
        return base.convert("RGB")

    def _render_north_frame(self, map_img_full, px, py, left, top, right, bottom, pex, pey):
        map_north = map_img_full.crop((left, top, right, bottom))
        cpx = px - left
        cpy = py - top
        cpex = pex - left
        cpey = pey - top
        map_north = self._draw_marker(map_north, cpx, cpy, cpex, cpey, radius=1)
        return map_north

    def _render_relative_frame(self, map_img_full, px, py, crop_w, crop_h, compass_bearing):
        dx, dy = self._gps_plotter.compass_bearing_to_dcoord(compass_bearing)
        dx_pix = dx
        dy_pix = -dy
        angle = math.atan2(dy_pix, dx_pix)
        rot_deg = math.degrees(math.pi / 2.0 - angle)
        half_span = int(math.ceil(max(crop_w, crop_h) * math.sqrt(2) / 2.0))
        reg_left = int(px - half_span)
        reg_top = int(py - half_span)
        reg_right = int(px + half_span)
        reg_bottom = int(py + half_span)
        reg_left = max(reg_left, 0)
        reg_top = max(reg_top, 0)
        reg_right = min(reg_right, map_img_full.width)
        reg_bottom = min(reg_bottom, map_img_full.height)
        region = map_img_full.crop((reg_left, reg_top, reg_right, reg_bottom))
        center = (px - reg_left, py - reg_top)
        map_rot = region.rotate(rot_deg, resample=Image.BILINEAR, center=center)
        left = int(center[0] - crop_w / 2.0)
        top = int(center[1] - crop_h / 2.0)
        right = left + crop_w
        bottom = top + crop_h
        map_relative = map_rot.crop((left, top, right, bottom))
        return map_relative

    def _render_full_frame(self, map_img_full, px, py, pex, pey):
        map_full = map_img_full.copy()
        map_full = self._draw_marker(map_full, px, py, pex, pey)
        return map_full

    def _render_minimal_frames(self, arrow_length=15, crop_m=50.0):
        map_img_full = Image.fromarray(self._gps_plotter.satellite_image)

        compass_bearing = self._get_hdf5_topic('imu/compass_bearing')
        latlong = self._get_hdf5_topic('gps/latlong')
        if np.isfinite(latlong).all():
            xy = self._gps_plotter.latlong_to_coordinate(latlong)
            x = float(xy[0])
            y = float(xy[1])
            height = map_img_full.height
            px = x
            py = height - 1 - y

            m_per_px_x, m_per_px_y = self._gps_plotter.meters_per_pixel()
            half_px_x = int(round((crop_m / 2.0) / m_per_px_x))
            half_px_y = int(round((crop_m / 2.0) / m_per_px_y))
            unclamped_left = int(px - half_px_x)
            unclamped_top = int(py - half_px_y)
            unclamped_right = int(px + half_px_x)
            unclamped_bottom = int(py + half_px_y)
            if (unclamped_left < 0 or unclamped_top < 0 or
                    unclamped_right > map_img_full.width or unclamped_bottom > map_img_full.height):
                if not self._warned_outside:
                    print("Warning: crop exceeds map bounds for", self._curr_hdf5_name)
                    self._warned_outside = True

            crop_w = unclamped_right - unclamped_left
            crop_h = unclamped_bottom - unclamped_top
            map_crop = Image.new("RGB", (crop_w, crop_h), (0, 0, 0))
            src_left = max(unclamped_left, 0)
            src_top = max(unclamped_top, 0)
            src_right = min(unclamped_right, map_img_full.width)
            src_bottom = min(unclamped_bottom, map_img_full.height)
            if src_right > src_left and src_bottom > src_top:
                region = map_img_full.crop((src_left, src_top, src_right, src_bottom))
                dst_left = src_left - unclamped_left
                dst_top = src_top - unclamped_top
                map_crop.paste(region, (dst_left, dst_top))

            dx, dy = self._gps_plotter.compass_bearing_to_dcoord(compass_bearing)
            ex = x + dx * (arrow_length / 2.0)
            ey = y + dy * (arrow_length / 2.0)
            pex = ex
            pey = height - 1 - ey
            crop_px = px - unclamped_left
            crop_py = py - unclamped_top
            crop_pex = pex - unclamped_left
            crop_pey = pey - unclamped_top
            crop_left = 0
            crop_top = 0
            crop_right = map_crop.width
            crop_bottom = map_crop.height
            north_frame = self._render_north_frame(map_crop, crop_px, crop_py, crop_left, crop_top, crop_right, crop_bottom, crop_pex, crop_pey)
            relative_frame = self._render_relative_frame(
                map_img_full, px, py, map_crop.width, map_crop.height, compass_bearing
            )
            full_frame = self._render_full_frame(map_img_full, px, py, pex, pey)
        else:
            north_frame = map_img_full
            relative_frame = map_img_full
            full_frame = map_img_full

        return {
            "north": north_frame,
            "relative": relative_frame,
            "full": full_frame,
        }

    ############
    ### Hdf5 ###
    ############

    def _load_hdf5(self):
        self._curr_hdf5 = h5py.File(self._hdf5_fnames[self._curr_hdf5_idx], 'r')
        self._curr_hdf5_len = len(self._curr_hdf5['collision/any'])

    def _apply_map_entry(self, entry):
        image = entry.get("image")
        if image is None and entry.get("image_path"):
            image = self._load_cached_map_by_path(entry["image_path"])
            if image is not None:
                entry["image"] = image
        if image is None:
            return False
        self._gps_plotter._naip_bbox = entry["bbox"]
        self._gps_plotter._img = image
        self._gps_plotter._img_shape = image.shape
        return True

    def _map_cache_key(self, bbox):
        year = getattr(self._gps_plotter, "_naip_year", None)
        key_str = "{0:.6f},{1:.6f},{2:.6f},{3:.6f}|{4}".format(
            bbox[0], bbox[1], bbox[2], bbox[3], year
        )
        return hashlib.sha1(key_str.encode("utf-8")).hexdigest()

    def _map_cache_path(self, bbox):
        key = self._map_cache_key(bbox)
        return os.path.join(self._map_cache_dir, f"naip_{key}.png")

    def _load_cached_map(self, bbox):
        path = self._map_cache_path(bbox)
        if not os.path.exists(path):
            return None
        try:
            return np.array(Image.open(path).convert("RGB"))
        except Exception:
            return None

    def _load_cached_map_by_path(self, path):
        if not path or not os.path.exists(path):
            return None
        try:
            return np.array(Image.open(path).convert("RGB"))
        except Exception:
            return None

    def _save_cached_map(self, bbox, image):
        path = self._map_cache_path(bbox)
        tmp_path = f"{path}.tmp.{os.getpid()}.png"
        Image.fromarray(image).save(tmp_path, format="PNG")
        os.replace(tmp_path, path)

    def _read_map_index(self):
        entries = []
        if not os.path.exists(self._map_index_path):
            return entries
        with open(self._map_index_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except Exception:
                    continue
                if "bbox" in data and "bbox_m" in data and "image_path" in data:
                    entries.append(data)
        return entries

    def _append_map_index(self, entry):
        record = {
            "bbox": entry["bbox"],
            "bbox_m": entry["bbox_m"],
            "image_path": entry["image_path"],
            "naip_year": getattr(self._gps_plotter, "_naip_year", None),
        }
        os.makedirs(self._map_cache_dir, exist_ok=True)
        with open(self._map_index_path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            existing_paths = set()
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except Exception:
                    continue
                path = data.get("image_path")
                if path:
                    existing_paths.add(path)
            if record["image_path"] not in existing_paths:
                f.write(json.dumps(record) + "\n")
                f.flush()
                os.fsync(f.fileno())
            fcntl.flock(f, fcntl.LOCK_UN)

    def _sync_map_cache(self):
        if not getattr(self._gps_plotter, "_use_naip", False):
            return
        existing = {e.get("image_path") for e in self._map_cache if e.get("image_path")}
        for entry in self._read_map_index():
            if entry["image_path"] in existing:
                continue
            self._map_cache.append(
                {
                    "bbox": entry["bbox"],
                    "bbox_m": entry["bbox_m"],
                    "image_path": entry["image_path"],
                    "image": None,
                }
            )
            existing.add(entry["image_path"])

    def _select_or_build_map(self, crop_m):
        if not getattr(self._gps_plotter, "_use_naip", False):
            return

        latlongs = np.array(self._curr_hdf5['gps/latlong'])
        if latlongs.ndim != 2 or latlongs.shape[1] < 2:
            return
        latlongs = latlongs[:, :2]
        mask = np.isfinite(latlongs).all(axis=1)
        if not np.any(mask):
            return
        latlongs = latlongs[mask]

        traj_mx, traj_my = self._gps_plotter.latlongs_to_meters(latlongs)
        min_mx, max_mx = float(np.min(traj_mx)), float(np.max(traj_mx))
        min_my, max_my = float(np.min(traj_my)), float(np.max(traj_my))
        check_pad_m = crop_m
        build_pad_m = max(crop_m / 2.0, 75.0)

        self._sync_map_cache()

        for entry in self._map_cache:
            map_min_mx, map_max_mx, map_min_my, map_max_my = entry["bbox_m"]
            if (min_mx - check_pad_m >= map_min_mx and max_mx + check_pad_m <= map_max_mx and
                    min_my - check_pad_m >= map_min_my and max_my + check_pad_m <= map_max_my):
                if self._apply_map_entry(entry):
                    return

        center_mx = float(np.mean(traj_mx))
        center_my = float(np.mean(traj_my))
        half_w = max(abs(max_mx - center_mx), abs(min_mx - center_mx)) + build_pad_m
        half_h = max(abs(max_my - center_my), abs(min_my - center_my)) + build_pad_m
        half_span = max(half_w, half_h)

        left = center_mx - half_span
        right = center_mx + half_span
        top = center_my + half_span
        bottom = center_my - half_span
        lat_top, lon_left = self._gps_plotter.meters_to_latlong(left, top)
        lat_bottom, lon_right = self._gps_plotter.meters_to_latlong(right, bottom)
        bbox = [min(lon_left, lon_right), min(lat_top, lat_bottom),
                max(lon_left, lon_right), max(lat_top, lat_bottom)]

        cached = self._load_cached_map(bbox)
        if cached is None:
            image = self._gps_plotter.fetch_naip_image(bbox)
            self._save_cached_map(bbox, image)
        else:
            image = cached
        image_path = self._map_cache_path(bbox)
        entry = {
            "bbox": bbox,
            "bbox_m": (left, right, bottom, top),
            "image": image,
            "image_path": image_path,
        }
        self._map_cache.append(entry)
        self._append_map_index(entry)
        self._apply_map_entry(entry)

    def _next_timestep(self):
        if (self._curr_hdf5_timestep == self._curr_hdf5_len - 1) and (self._curr_hdf5_idx == len(self._hdf5_fnames) - 1):
            return # at the end, do nothing

        self._curr_hdf5_timestep += 1
        if self._curr_hdf5_timestep >= self._curr_hdf5_len:
            self._curr_hdf5_idx += 1
            self._load_hdf5()
            self._curr_hdf5_timestep = 0

    def _prev_timestep(self):
        if (self._curr_hdf5_timestep == 0) and (self._curr_hdf5_idx == 0):
            return # at the beginning, do nothing

        self._curr_hdf5_timestep -= 1
        if self._curr_hdf5_timestep < 0:
            self._curr_hdf5_idx -= 1
            self._load_hdf5()
            self._curr_hdf5_timestep = self._curr_hdf5_len - 1

    def _next_hdf5(self):
        if self._curr_hdf5_idx == len(self._hdf5_fnames) - 1:
            return # at the end, do nothing

        self._curr_hdf5_idx += 1
        self._load_hdf5()
        self._curr_hdf5_timestep = 0

    def _prev_hdf5(self):
        if self._curr_hdf5_idx == 0:
            return # at the beginning, do nothing

        self._curr_hdf5_idx -= 1
        self._load_hdf5()
        self._curr_hdf5_timestep = 0

    def _next_hdf5_end(self):
        if self._curr_hdf5_idx == len(self._hdf5_fnames) - 1:
            pass # at the end, do nothing
        else:
            self._curr_hdf5_idx += 1

        self._load_hdf5()
        self._curr_hdf5_timestep = self._curr_hdf5_len - 1

    def _prev_hdf5_end(self):
        if self._curr_hdf5_idx == 0:
            pass  # at the end, do nothing
        else:
            self._curr_hdf5_idx -= 1

        self._load_hdf5()
        self._curr_hdf5_timestep = self._curr_hdf5_len - 1

    #################
    ### Visualize ###
    #################

    def _get_hdf5_topic(self, topic):
        value = self._curr_hdf5[topic][self._curr_hdf5_timestep]
        if isinstance(value, (np.bytes_, bytes)):
            value = bytes2im(value)
        return value

    def _plot_lidar(self):
        lidar = self._get_hdf5_topic('lidar')
        assert len(lidar) == 360

        measurement_indices = list(range(300, 360)) + list(range(0, 60))
        angles = np.deg2rad(np.linspace(30, 150., 120))
        lidar = lidar[measurement_indices]
        lidar_notfinite = np.logical_not(np.isfinite(lidar))
        max_range = 15.
        lidar[lidar_notfinite] = max_range

        x = lidar * np.cos(angles)
        y = lidar * np.sin(angles)
        c = [to_rgb('r') if notfinite else to_rgb('k') for notfinite in lidar_notfinite]

        self._pyblit_lidar.draw(x, y, c=c, s=2.)
        self._pyblit_lidar_ax.ax.set_xlim((-16, 16))
        self._pyblit_lidar_ax.ax.set_ylim((0, 16))
        self._pyblit_lidar_ax.ax.set_aspect('equal')
        self._pyblit_lidar_ax.draw()

    def _plot_speedsteer(self):
        commanded_linvel = self._get_hdf5_topic('commands/linear_velocity')
        commanded_angvel = -self._get_hdf5_topic('commands/angular_velocity')
        actual_linvel = self._get_hdf5_topic('jackal/linear_velocity')
        actual_angvel = -self._get_hdf5_topic('jackal/angular_velocity')

        self._pyblit_speedsteer_commanded_linvel.draw([0, 0], [0, commanded_linvel],
                                                      linestyle='-', color='k', linewidth=10.0, label='Commanded')
        self._pyblit_speedsteer_commanded_angvel.draw([0, commanded_angvel], [0, 0],
                                                      linestyle='-', color='k', linewidth=10.0)
        self._pyblit_speedsteer_actual_linvel.draw([0, 0], [0, actual_linvel],
                                                   linestyle='-', color='c', linewidth=4.0, label='Actual')
        self._pyblit_speedsteer_actual_angvel.draw([0, actual_angvel], [0, 0],
                                                   linestyle='-', color='c', linewidth=4.0)
        self._pyblit_speedsteer_legend.draw(loc='lower left')
        ax = self._pyblit_speedsteer_ax.ax
        ax.set_xlim((-1.5, 1.5))
        ax.set_ylim((-1.5, 1.5))
        ax.set_title('Speed / Steer')
        self._pyblit_speedsteer_ax.draw()

    def _plot_collision(self):
        topics = ['collision/{0}'.format(name) for name in
                  ('any', 'physical', 'close', 'flipped', 'stuck', 'outside_geofence')]
        colls = [self._get_hdf5_topic(topic) for topic in topics]

        self._pyblit_coll.draw(
            np.arange(len(colls)),
            colls,
            tick_label=[topic.replace('collision/', '').replace('outside_', '') for topic in topics],
            color='r'
        )
        ax = self._pyblit_coll_ax.ax
        ax.set_title('Collision')
        ax.set_xlim((-0.5, len(colls) + 0.5))
        ax.set_ylim((0, 1))
        for tick in ax.get_xticklabels():
            tick.set_rotation(45)
        self._pyblit_coll_ax.draw()

    def _plot_imu(self):
        linacc = self._get_hdf5_topic('imu/linear_acceleration')
        angvel = self._get_hdf5_topic('imu/angular_velocity')
        jackal_linacc = self._get_hdf5_topic('jackal/imu/linear_acceleration')
        jackal_angvel = self._get_hdf5_topic('jackal/imu/angular_velocity')

        linacc[2] = -linacc[2] + 9.81 # negative since upside down, and subtract off gravity offset
        jackal_linacc[2] -= 9.81

        self._pyblit_imu.draw(
            np.arange(6),
            np.concatenate((linacc, angvel)),
            tick_label=['linacc', '', '', 'angvel', '', ''],
            color='k',
            width=0.8
        )
        self._pyblit_imu_jackal.draw(
            np.arange(6),
            np.concatenate((jackal_linacc, jackal_angvel)),
            tick_label=['linacc', '', '', 'angvel', '', ''],
            color='r',
            width=0.5
        )
        ax = self._pyblit_imu_ax.ax
        ax.set_title('IMU')
        ax.set_xlim((-0.5, 6.5))
        ax.set_ylim((-3., 3.))
        for tick in ax.get_xticklabels():
            tick.set_rotation(45)
        self._pyblit_imu_ax.draw()

    def _plot_gpscompass(self):
        compass_bearing = self._get_hdf5_topic('imu/compass_bearing')
        latlong = self._get_hdf5_topic('gps/latlong')
        if not np.isfinite(latlong).all():
            latlong = self._gps_plotter.SE_LATLONG
            color = (1., 1., 1., 0.)
        else:
            color = 'r'
        self._gps_plotter.plot_latlong_and_compass_bearing(self._ax_gpscompass, latlong, compass_bearing, color=color)

    def _update_visualization(self, show=False):
        self._pyblit_rgb_left.draw(self._get_hdf5_topic('images/rgb_left'))
        self._pyblit_rgb_left_ax.draw()

        self._pyblit_rgb_right.draw(self._get_hdf5_topic('images/rgb_right'))
        self._pyblit_rgb_right_illuminance.draw(
            0.25,
            0.0,
            text='Illuminance: {0:.0f}'.format(self._get_hdf5_topic('android/illuminance')),
            transform=self._pyblit_rgb_right_ax.ax.transAxes, fontsize=11, color='w')
        self._pyblit_rgb_right_ax.draw()

        self._pyblit_thermal.draw(self._get_hdf5_topic('images/thermal'))
        self._pyblit_thermal_text.draw(
            0.05,
            0.9,
            text='{4}\n{0}/{1}, {2}/{3}'.format(self._curr_hdf5_timestep + 1, self._curr_hdf5_len,
                                                          self._curr_hdf5_idx + 1, len(self._hdf5_fnames),
                                                          os.path.basename(self._hdf5_fnames[self._curr_hdf5_idx])),
            transform=self._pyblit_thermal_ax.ax.transAxes, fontsize=11, color='w')
        self._pyblit_thermal_ax.draw()

        self._plot_lidar()


        self._plot_speedsteer()
        self._plot_collision()
        self._plot_imu()
        self._plot_gpscompass()

        if show and not self._plot_is_showing:
            plt.show(block=False)
            self._plot_is_showing = True
            plt.pause(0.01)
        self._f.canvas.flush_events()

    def save_current_frame(self, output_path, dpi=150):
        self._update_visualization(show=False)
        self._f.savefig(output_path, dpi=dpi, bbox_inches='tight')

    ###########
    ### Run ###
    ###########

    def _run_current_hdf5(self, output_dir, hdf5_id, arrow_length=15, crop_m=50.0):
        self._curr_hdf5_name = hdf5_id
        self._warned_outside = False
        self._select_or_build_map(crop_m)
        hdf5_dir = os.path.join(output_dir, hdf5_id)
        full_dir = os.path.join(hdf5_dir, "full")
        rel_dir = os.path.join(hdf5_dir, "rel")
        north_dir = os.path.join(hdf5_dir, "north")
        os.makedirs(full_dir, exist_ok=True)
        os.makedirs(rel_dir, exist_ok=True)
        os.makedirs(north_dir, exist_ok=True)
        for t_idx in tqdm(range(self._curr_hdf5_len), desc=hdf5_id, leave=False):
            self._curr_hdf5_timestep = t_idx
            frames = self._render_minimal_frames(arrow_length=arrow_length, crop_m=crop_m)
            frames["north"].save(os.path.join(north_dir, f"{t_idx}.jpg"), quality=95)
            frames["relative"].save(os.path.join(rel_dir, f"{t_idx}.jpg"), quality=95)
            frames["full"].save(os.path.join(full_dir, f"{t_idx}.jpg"), quality=95)
        self.close()

    def run(self, output_dir="output", num_workers=None, arrow_length=15, crop_m=50.0):
        os.makedirs(output_dir, exist_ok=True)
        if num_workers is None:
            num_workers = max(1, (os.cpu_count() or 1) - 1)
        if num_workers > 1:
            self._ensure_satellite_image()
            ctx = mp.get_context("spawn")
            args = [
                (fname, output_dir, self._gps_kwargs, arrow_length, crop_m)
                for fname in self._hdf5_fnames
            ]
            with ctx.Pool(processes=num_workers) as pool:
                pool.map(_process_hdf5, args)
            return
        for hdf5_idx in range(len(self._hdf5_fnames)):
            self._curr_hdf5_idx = hdf5_idx
            self._load_hdf5()
            hdf5_id = os.path.splitext(os.path.basename(self._hdf5_fnames[hdf5_idx]))[0]
            self._run_current_hdf5(output_dir, hdf5_id, arrow_length=arrow_length, crop_m=crop_m)
