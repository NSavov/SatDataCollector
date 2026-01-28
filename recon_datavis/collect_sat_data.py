import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.recon_datavis.hdf5_visualizer import HDF5Visualizer
from src.recon_datavis.utils import get_files_ending_with

parser = argparse.ArgumentParser()
parser.add_argument('--folders', nargs='+', help='list of folders containing hdf5s')
parser.add_argument('--horizon', type=int, default=8)
parser.add_argument('--api-key', default=None, help='Google Maps API key')
parser.add_argument('--satellite-image', default=None, help='path to a local satellite image')
parser.add_argument('--gmap', action='store_true', help='use Google Maps imagery instead of NAIP')
parser.add_argument('--naip-year', default=None, help='NAIP year (optional)')
parser.add_argument('--output-dir', default=None, help='output directory for saved frames')
parser.add_argument('--num-workers', type=int, default=None, help='number of worker processes')
def main():
    args = parser.parse_args()

    if args.gmap and args.satellite_image:
        raise ValueError("Use either --gmap or --satellite-image, not both.")

    gps_kwargs = {}
    if args.api_key is not None:
        gps_kwargs["google_maps_api_key"] = args.api_key
    if args.satellite_image is not None:
        gps_kwargs["satellite_img_fname"] = args.satellite_image
    if not args.gmap and args.satellite_image is None:
        gps_kwargs["use_naip"] = True
        gps_kwargs["naip_year"] = args.naip_year
        gps_kwargs["google_maps_api_key"] = None

    hdf5_fnames = get_files_ending_with(args.folders, '.hdf5')
    hdf5_visualizer = HDF5Visualizer(hdf5_fnames, gps_kwargs=gps_kwargs)
    output_dir = args.output_dir or os.path.join(os.path.dirname(__file__), "output")
    hdf5_visualizer.run(output_dir=output_dir, num_workers=args.num_workers)
    print("Saved visualizations to", output_dir)


if __name__ == "__main__":
    main()
