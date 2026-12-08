"""Dataset and producer-provenance CLI options used by training tools."""
from argparse import BooleanOptionalAction


def add_data_options(parser, *, dataset_required, default):
    parser.add_argument('--dataset', required=dataset_required, default=default,
                        help='Dataset directory or manifest JSON')
    parser.add_argument('--cache', default=default, help='Defaults to feature_cache beside the manifest')
    parser.add_argument('--backbone', dest='backbone_path', default=default,
                        help='Local DINOv2-Small model directory')
    parser.add_argument('--producer-torch-version', default=default)
    parser.add_argument('--producer-matmul-precision', dest='matmul_precision', default=default,
                        choices=('highest', 'high', 'medium'))
    parser.add_argument('--producer-cuda-matmul-tf32', dest='cuda_matmul_tf32',
                        action=BooleanOptionalAction, default=default)
    parser.add_argument('--producer-cudnn-tf32', dest='cudnn_tf32',
                        action=BooleanOptionalAction, default=default)
