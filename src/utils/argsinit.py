import argparse


def AddModelArgs(parser):
    parser.add_argument("--lora", action="store_true", help="whether use lora fine-tuning")
    parser.add_argument("--ln_grad", action="store_true",
                        help="whether to update LayerNorm / wpe parameters of the LLM")
    parser.add_argument("--causal", default=0, type=int, help="LLM causal attention")
    parser.add_argument("--prompt_prefix", default=None, type=str,
                        help="optional natural-language prompt prefix")

    parser.add_argument("--node_embedding", action="store_true")

    parser.add_argument("--model", default="gpt2", type=str,
                        choices=["gpt2", "llama3", "transformer"])
    parser.add_argument("--llm_layers", default=None, type=int)

    parser.add_argument("--dropout", default=0, type=float)
    parser.add_argument("--trunc_k", default=16, type=int)
    parser.add_argument("--t_dim", default=64, type=int)
    parser.add_argument("--node_emb_dim", default=128, type=int)

    parser.add_argument("--group_dim", default=128, type=int)
    parser.add_argument("--group_num", default=32, type=int)
    parser.add_argument("--select_num", default=3, type=int,
                        help="top-K neighbors used by the semantic mask")

    
    parser.add_argument("--patch_len", default=3, type=int,
                        help="length of each patch; sample_len must be divisible by patch_len")

    
    parser.add_argument("--alpha", default=0.1, type=float,
                        help="coefficient of grouping loss in total loss")

    
    parser.add_argument("--mp_layers", default=2, type=int,
                        help="number of message passing layers L in the Structural Token Sorting Module")


def AddDataArgs(parser):
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--adj_filename", default=None, type=str)
    parser.add_argument("--sample_len", default=12, type=int)
    parser.add_argument("--predict_len", default=12, type=int)
    parser.add_argument("--train_ratio", default=0.6, type=float)
    parser.add_argument("--val_ratio", default=0.2, type=float)
    parser.add_argument("--input_dim", default=1, type=int)
    parser.add_argument("--output_dim", default=1, type=int)


def AddTrainArgs(parser):
    parser.add_argument("--lr", default=0.001, type=float)
    parser.add_argument("--weight_decay", default=0.05, type=float)
    parser.add_argument("--batch_size", default=4, type=int)
    parser.add_argument("--epoch", default=100, type=int)
    parser.add_argument("--val_epoch", default=5, type=int)
    parser.add_argument("--test_epoch", default=5, type=int)
    parser.add_argument("--patience", default=100, type=int)


def InitArgs():
    parser = argparse.ArgumentParser()

    parser.add_argument("--desc", default='lagllm', type=str, help="run description")
    parser.add_argument("--log_root", default='../logs', type=str, help="log root directory")

    parser.add_argument("--from_pretrained_model", default=None, type=str)
    parser.add_argument("--zero_shot", action="store_true")
    parser.add_argument("--nni", action="store_true")
    parser.add_argument("--save_result", action="store_true")
    parser.add_argument("--few_shot", default=1, type=float)
    parser.add_argument("--node_shuffle_seed", default=None, type=int)
    parser.add_argument("--trainset_dynamic_missing", action="store_true")

    parser.add_argument("--task", default='prediction',
                        choices=['prediction', 'imputation', 'all'], type=str)
    parser.add_argument("--target_strategy", default='random',
                        choices=['random', 'hybrid'], type=str)

    AddDataArgs(parser)
    AddModelArgs(parser)
    AddTrainArgs(parser)

    return parser.parse_args()
