import numpy as np
import planetary_computer as pc
import rasterio
from PIL import Image
from pystac_client import Client
from rasterio.windows import from_bounds

# STAC API endpoint
catalog = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")  # :contentReference[oaicite:1]{index=1}

# bbox = [min_lon, min_lat, max_lon, max_lat]
bbox = [-122.55, 47.55, -122.30, 47.75]

search = catalog.search(
    collections=["naip"],
    bbox=bbox,
)

items = list(search.items())
print("items:", len(items))
if not items:
    raise RuntimeError("No NAIP items found for the given bbox/year")
item = items[0]
# NAIP items typically have an "image" asset (COG)
asset = item.assets["image"]

# Sign the asset URL for access
signed = pc.sign(asset.href)

print("COG URL:", signed)


with rasterio.open(signed) as src:
    # request a window in the same CRS as the dataset (often EPSG:3857 or EPSG:269xx)
    # easiest: use src.bounds / src.crs to transform your bbox properly if needed
    window = from_bounds(*src.bounds, transform=src.transform)  # example: entire image
    arr = src.read([1,2,3], window=window)  # RGB
    print(arr.shape)
    rgb = np.transpose(arr, (1, 2, 0))  # H x W x C
    Image.fromarray(rgb).save("naip_satellite.png")
