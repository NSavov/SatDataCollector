"""
Lots taken from: https://stackoverflow.com/questions/7490491/capture-embedded-google-map-image-with-python
"""
from io import BytesIO
import numpy as np
import os
from PIL import Image
import requests
import sys


EARTH_RADIUS = 6378137
EQUATOR_CIRCUMFERENCE = 2 * np.pi * EARTH_RADIUS
INITIAL_RESOLUTION = EQUATOR_CIRCUMFERENCE / 256.0
ORIGIN_SHIFT = EQUATOR_CIRCUMFERENCE / 2.0

from recon_datavis.gps.conversions import latlong_to_utm, utm_to_latlong


class GPSPlotter(object):

    def __init__(self,
                 nw_latlong=(37.915265, -122.334964),
                 se_latlong=(37.914700, -122.334358),
                 zoom=21,
                 satellite_img_fname="current.png",
                #  satellite_img_fname=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rfs_satellite.png'),
                 google_maps_api_key="AIzaSyCj77sQFM1rcIjh0G2ksNFMxzph9jWnmSE",
                 use_naip=False,
                 naip_year=None,
                 tile_size=640):
        if zoom > 21:
            print("Requested zoom", zoom, "exceeds Google Static Maps max; clamping to 21.")
            zoom = 21
        self.nw_latlong = nw_latlong
        self.se_latlong = se_latlong
        self._zoom = zoom
        self._satellite_img_fname = satellite_img_fname
        self._use_naip = use_naip
        self._naip_year = naip_year
        self._tile_size = tile_size
        self._naip_bbox = self._naip_bbox_for_tiles() if self._use_naip else None
        
        if not os.path.exists(self._satellite_img_fname):
            if not self._use_naip:
                assert google_maps_api_key is not None
            self._save_satellite_image(google_maps_api_key)
        assert os.path.exists(self._satellite_img_fname)
        self._img = np.array(Image.open(self._satellite_img_fname))
        self._img_shape = self._img.shape

        x_c0, y_c0 = self.latlong_to_pixels(*self.nw_latlong)
        x_c1, y_c1 = self.latlong_to_pixels(*self.se_latlong)

        self._bottom_left_pixel = np.array([min(x_c0, x_c1), min(y_c0, y_c1)])
        self._top_right_pixel = np.array([max(x_c0, x_c1), max(y_c0, y_c1)])

        self._plt_latlong_and_compass_bearing_dict = dict()
        self._plt_utms_dicts = dict()

    @property
    def satellite_image(self):
        return self._img.copy()

    def latlong_to_coordinate(self, latlong):
        latlong = np.array(latlong)
        if len(latlong.shape) > 1:
            return np.array([self.latlong_to_coordinate(l_i) for l_i in latlong])

        if self._use_naip and self._naip_bbox is not None:
            min_lon, min_lat, max_lon, max_lat = self._naip_bbox
            lon, lat = float(latlong[1]), float(latlong[0])
            width = float(self._img_shape[1])
            height = float(self._img_shape[0])
            x = (lon - min_lon) / (max_lon - min_lon) * width
            y = (lat - min_lat) / (max_lat - min_lat) * height
            return np.array([x, y])

        pixel_absolute = np.array(self.latlong_to_pixels(*latlong))
        # assert np.all(pixel_absolute >= self._bottom_left_pixel) and np.all(pixel_absolute <= self._top_right_pixel)
        pixel = pixel_absolute - self._bottom_left_pixel
        return pixel

    def meters_per_pixel(self):
        if self._use_naip and self._naip_bbox is not None and hasattr(self, "_img_shape"):
            min_lon, min_lat, max_lon, max_lat = self._naip_bbox
            min_mx, min_my = self.latlong_to_meters(min_lat, min_lon)
            max_mx, max_my = self.latlong_to_meters(max_lat, max_lon)
            width_m = abs(max_mx - min_mx)
            height_m = abs(max_my - min_my)
            height, width = self._img_shape[0], self._img_shape[1]
            return width_m / width, height_m / height
        center_lat = (self.nw_latlong[0] + self.se_latlong[0]) / 2.0
        m_per_px = 156543.03392 * np.cos(np.deg2rad(center_lat)) / (2 ** self._zoom)
        return m_per_px, m_per_px

    def utm_to_coordinate(self, utm):
        return self.latlong_to_coordinate(utm_to_latlong(utm))

    def compass_bearing_to_dcoord(self, compass_bearing):
        offset = -np.pi / 2.
        dx, dy = np.array([np.cos(compass_bearing + offset), -np.sin(compass_bearing + offset)])
        return np.array([dx, dy])

    def plot_latlong_path(self, ax, latlong, latlong_ar, blit=True, color_path='b', color='r'):
        x, y = self.latlong_to_coordinate(latlong)
        coord_ar = np.array([self.latlong_to_coordinate(latlong_ar[i]) for i in range(len(latlong_ar))])
        ax.cla()

        imshow = ax.imshow(np.flipud(self._img), origin='lower')
        # curr_point = ax.plot(x, y, color=color, marker='x', ms=5.)
        path = ax.plot(coord_ar[:, 0], coord_ar[:, 1], color=color_path, lw=3.)

            # if blit:
            #     ax.draw_artist(ax.patch)
            #     ax.draw_artist(imshow)
            #     ax.draw_artist(curr_point)
            #     ax.draw_artist(path)


    def plot_latlong(self, ax, latlong, blit=True, color='r'):
        return self.plot_utm(ax, latlong_to_utm(latlong), blit=blit, color=color)

    def plot_latlong_and_compass_bearing(self, ax, latlong, compass_bearing, blit=True, color='r'):
        return self.plot_utm_and_compass_bearing(ax, latlong_to_utm(latlong), compass_bearing, blit=blit, color=color)

    def plot_utm_and_compass_bearing(self, ax, utm, compass_bearing,
                                     blit=True, color='r', arrow_length=15, arrow_head_width=10):
        x, y = self.utm_to_coordinate(utm)
        dx, dy = arrow_length * self.compass_bearing_to_dcoord(compass_bearing)

        if ax not in self._plt_latlong_and_compass_bearing_dict:
            imshow = ax.imshow(np.flipud(self._img), origin='lower')
            dot, = ax.plot([x], [y], marker='o', markersize=6, color=color)
            line, = ax.plot([x, x + dx], [y, y + dy], color=color, linewidth=2.0)
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
            self._plt_latlong_and_compass_bearing_dict[ax] = (imshow, dot, line)
        else:
            imshow, dot, line = self._plt_latlong_and_compass_bearing_dict[ax]
            dot.remove()
            line.remove()
            dot, = ax.plot([x], [y], marker='o', markersize=6, color=color)
            line, = ax.plot([x, x + dx], [y, y + dy], color=color, linewidth=2.0)
            self._plt_latlong_and_compass_bearing_dict[ax] = (imshow, dot, line)

            if blit:
                ax.draw_artist(ax.patch)
                ax.draw_artist(imshow)
                ax.draw_artist(dot)
                ax.draw_artist(line)
                ax.figure.canvas.blit(ax.bbox)

    def plot_utm(self, ax, utm,
                                     blit=True, color='r', arrow_length=15, arrow_head_width=10):
        x, y = self.utm_to_coordinate(utm)

        if ax not in self._plt_latlong_and_compass_bearing_dict:
            imshow = ax.imshow(np.flipud(self._img), origin='lower')
            arrow = ax.arrow(x, y, 0, 0, color=color, head_width=arrow_head_width)
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
            self._plt_latlong_and_compass_bearing_dict[ax] = (imshow, arrow)
        else:
            imshow, arrow = self._plt_latlong_and_compass_bearing_dict[ax]
            arrow.remove()
            arrow = ax.arrow(x, y, 0, 0, color=color, head_width=arrow_head_width)
            self._plt_latlong_and_compass_bearing_dict[ax] = (imshow, arrow)

            if blit:
                ax.draw_artist(ax.patch)
                ax.draw_artist(imshow)
                ax.draw_artist(arrow)
                ax.figure.canvas.blit(ax.bbox)

    def plot_latlong_density(self, ax, latlongs, include_image=True, include_colorbar=False, **kwargs):
        xy = filter(lambda x: x is not None,
                    [self.latlong_to_coordinate(latlong) for latlong in latlongs])
        xy = np.array(list(xy))

        if include_image:
            ax.imshow(np.flipud(np.array(Image.fromarray(self._img).convert('L'))), cmap='gray', origin='lower')

        gridsize = 20
        hb = ax.hexbin(
            xy[:, 0], xy[:, 1],
            gridsize=gridsize,
            **kwargs
        )

        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        if include_colorbar:
            cb = ax.figure.colorbar(hb, ax=ax)

    #######################
    ### Google maps API ###
    #######################

    def latlong_to_pixels(self, lat, lon):
        mx = (lon * ORIGIN_SHIFT) / 180.0
        my = np.log(np.tan((90 + lat) * np.pi / 360.0)) / (np.pi / 180.0)
        my = (my * ORIGIN_SHIFT) / 180.0
        res = INITIAL_RESOLUTION / (2 ** self._zoom)
        px = (mx + ORIGIN_SHIFT) / res
        py = (my + ORIGIN_SHIFT) / res
        return px, py

    def pixels_to_latlong(self, px, py):
        res = INITIAL_RESOLUTION / (2 ** self._zoom)
        mx = px * res - ORIGIN_SHIFT
        my = py * res - ORIGIN_SHIFT
        lat = (my / ORIGIN_SHIFT) * 180.0
        lat = 180 / np.pi * (2 * np.arctan(np.exp(lat * np.pi / 180.0)) - np.pi / 2.0)
        lon = (mx / ORIGIN_SHIFT) * 180.0
        return lat, lon

    def latlong_to_meters(self, lat, lon):
        mx = (lon * ORIGIN_SHIFT) / 180.0
        my = np.log(np.tan((90 + lat) * np.pi / 360.0)) / (np.pi / 180.0)
        my = (my * ORIGIN_SHIFT) / 180.0
        return mx, my

    def meters_to_latlong(self, mx, my):
        lat = (my / ORIGIN_SHIFT) * 180.0
        lat = 180 / np.pi * (2 * np.arctan(np.exp(lat * np.pi / 180.0)) - np.pi / 2.0)
        lon = (mx / ORIGIN_SHIFT) * 180.0
        return lat, lon

    def latlongs_to_meters(self, latlongs):
        latlongs = np.array(latlongs)
        lat = latlongs[:, 0]
        lon = latlongs[:, 1]
        mx = (lon * ORIGIN_SHIFT) / 180.0
        my = np.log(np.tan((90 + lat) * np.pi / 360.0)) / (np.pi / 180.0)
        my = (my * ORIGIN_SHIFT) / 180.0
        return mx, my

    def _save_satellite_image(self, google_maps_api_key):
        if self._use_naip:
            self._save_naip_image()
            return

        # Build a 3x3 grid of tiles centered at the midpoint of the configured bounds.
        center_lat = (self.nw_latlong[0] + self.se_latlong[0]) / 2.0
        center_lon = (self.nw_latlong[1] + self.se_latlong[1]) / 2.0
        meters_per_px = 156543.03392 * np.cos(np.deg2rad(center_lat)) / (2 ** self._zoom)
        print("Google maps meters per pixel:", meters_per_px)

        scale = 1
        tile_size = self._tile_size

        base_px, base_py = self.latlong_to_pixels(center_lat, center_lon)
        final = Image.new("RGB", (tile_size * 3, tile_size * 3))
        url = 'http://maps.google.com/maps/api/staticmap'

        for row, dy in enumerate([1, 0, -1]):
            for col, dx in enumerate([-1, 0, 1]):
                px = base_px + dx * tile_size
                py = base_py + dy * tile_size
                latn, lonn = self.pixels_to_latlong(px, py)
                position = ','.join((str(latn), str(lonn)))
                print(col, row, position)
                urlparams = {
                    'center': position,
                    'zoom': str(self._zoom),
                    'size': '%dx%d' % (tile_size, tile_size),
                    'maptype': 'satellite',
                    'sensor': 'false',
                    'scale': scale,
                }
                if google_maps_api_key is not None:
                    urlparams['key'] = google_maps_api_key

                try:
                    response = requests.get(url, params=urlparams)
                    response.raise_for_status()
                except requests.exceptions.RequestException as e:
                    print(e)
                    sys.exit(1)

                im = Image.open(BytesIO(response.content))
                final.paste(im, (col * tile_size, row * tile_size))

        final.save(self._satellite_img_fname)

    def _naip_bbox_for_tiles(self):
        center_lat = (self.nw_latlong[0] + self.se_latlong[0]) / 2.0
        center_lon = (self.nw_latlong[1] + self.se_latlong[1]) / 2.0
        center_mx, center_my = self.latlong_to_meters(center_lat, center_lon)
        half_span_m = 80.0
        left = center_mx - half_span_m
        right = center_mx + half_span_m
        top = center_my + half_span_m
        bottom = center_my - half_span_m
        lat_top, lon_left = self.meters_to_latlong(left, top)
        lat_bottom, lon_right = self.meters_to_latlong(right, bottom)
        min_lat = min(lat_top, lat_bottom)
        max_lat = max(lat_top, lat_bottom)
        min_lon = min(lon_left, lon_right)
        max_lon = max(lon_left, lon_right)
        return [min_lon, min_lat, max_lon, max_lat]

    def _save_naip_image(self):
        from PIL import Image as PILImage
        bbox = self._naip_bbox or self._naip_bbox_for_tiles()
        img = self.fetch_naip_image(bbox)
        PILImage.fromarray(img).save(self._satellite_img_fname)

    def fetch_naip_image(self, bbox):
        import numpy as np
        import planetary_computer as pc
        import rasterio
        from pystac_client import Client
        from rasterio.windows import from_bounds
        from rasterio.warp import transform_bounds
        catalog = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
        query = {"naip:year": {"eq": int(self._naip_year)}} if self._naip_year is not None else None
        search = catalog.search(collections=["naip"], bbox=bbox, query=query)

        items = list(search.items())
        if not items:
            raise RuntimeError("No NAIP items found for the computed bbox/year")
        item = items[0]
        asset = item.assets["image"]
        signed = pc.sign(asset.href)

        with rasterio.open(signed) as src:
            if src.crs:
                bounds = transform_bounds("EPSG:4326", src.crs, *bbox, densify_pts=21)
            else:
                bounds = bbox
            window = from_bounds(*bounds, transform=src.transform)
            arr = src.read([1, 2, 3], window=window)
            rgb = np.transpose(arr, (1, 2, 0))
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            return rgb


class AllRfsGPSPlotter(GPSPlotter):

    def __init__(self, google_maps_api_key=None):
        super(AllRfsGPSPlotter, self).__init__(
            nw_latlong=(37.920236, -122.339465),
            se_latlong=(37.911224, -122.329813),
            satellite_img_fname=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'all_rfs_satellite.png'),
            google_maps_api_key=google_maps_api_key
        )
