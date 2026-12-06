"""Stage a four-second view from the start or end of each verified HABS clip."""

from stage_end_aligned_windows import stage_archive, stage_parser


def main():
    parser = stage_parser(__doc__)
    parser.add_argument("--edge", choices=("onset", "end"), required=True)
    args = parser.parse_args()
    stage_archive(args, 4.0, f"clip_{args.edge}")


if __name__ == "__main__":
    main()
