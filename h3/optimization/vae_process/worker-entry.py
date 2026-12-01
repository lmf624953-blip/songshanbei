#!/usr/bin/env python3
"""Start one independent VAE worker on inherited anonymous pipes."""

import argparse

import torch

from worker import worker
from pipe_transport import TensorPipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--read-fd", type=int, required=True)
    parser.add_argument("--write-fd", type=int, required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args()
    connection = TensorPipe(args.read_fd, args.write_fd)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each VAE worker must see exactly its assigned device")
    worker(args.model, args.rank, connection, args.log, 0)


if __name__ == "__main__":
    main()
