import argparse
from sinden_beta.distributed.codec import compress_directory

parser = argparse.ArgumentParser(description="Compress SINDEN-BETA package as tar.zst.")
parser.add_argument("source", nargs="?", default=".")
parser.add_argument("--output", default="sinden-beta-package.tar.zst")
parser.add_argument("--level", type=int, default=10)
args = parser.parse_args()
print(compress_directory(args.source, args.output, args.level))
