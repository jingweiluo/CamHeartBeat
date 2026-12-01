"""Export reference review candidates and independent AM/FM/BW controls."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from respiration.diagnostics import audit_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--window-s', type=float, default=32)
    parser.add_argument('--stride-s', type=float, default=5)
    parser.add_argument('--max-plots-per-record', type=int, default=4)
    args = parser.parse_args()
    result = audit_index(args.index, args.output, args.window_s, args.stride_s, args.max_plots_per_record)
    print(json.dumps({k: result[k] for k in ('n_windows', 'n_reference_valid', 'sync_unverified')}))


if __name__ == '__main__':
    main()
