import os
import copy
import random
import string

import numpy as np
import torch

from transformers import AutoTokenizer, GPT2Tokenizer, GPT2Model

try:
    import nni
except Exception:
    nni = None

from utils.utils import get_time_str, check_dir, draw_loss_line, get_randmask
from logger import getlogger
from model.model import LagLLM
from model.llm import GPT2, LLAMA3, Transformer, LLM_PATH, _resolve_local_path


DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
from data.data import load_data
from utils.metrics import cal_metrics
from utils.argsinit import InitArgs


random_str = lambda: ''.join(random.sample(string.ascii_letters + string.digits, 6))


def TrainEpoch(loader, model, optim, loss_fn, prompt_prefix, scaler, need_step: bool):
    model.train() if need_step else model.eval()

    loss_item = 0
    count = 0

    for input, target, timestamp, cond_mask, ob_mask in loader:
        B, T, N, F = input.shape

        if args.task == 'prediction':
            cond_mask = ob_mask[:, :T]
        if args.trainset_dynamic_missing and need_step:
            cond_mask = get_randmask(cond_mask, 0, 0.1)

        input = torch.where(cond_mask == 0, 0, input)
        input = input.permute(0, 2, 1, 3).contiguous().view(B, N, -1)

        predict, other_loss = model(input, timestamp, prompt_prefix, cond_mask)

        predict = predict.view(B, N, -1, args.output_dim).permute(0, 2, 1, 3).contiguous()
        predict = scaler.inverse_transform(predict)

        if args.task != 'prediction':
            cond_mask = torch.concat(
                (cond_mask, torch.zeros(B, ob_mask.shape[1] - cond_mask.shape[1], N, F, device=cond_mask.device)),
                dim=1,
            )
            eval_mask = (ob_mask - cond_mask).bool()[..., :args.output_dim]
        else:
            eval_mask = ob_mask[:, -args.predict_len:].bool()[..., :args.output_dim]

        loss = loss_fn(predict[eval_mask], target[eval_mask])
        loss_item += loss.item()
        count += 1

        if need_step:
            optim.zero_grad()
            L = loss
            for l in other_loss:
                L = L + l
            L.backward()
            optim.step()

    if count:
        loss_item /= count
    return loss_item


def TestEpoch(loader, model, prompt_prefix, scaler, save=False):
    with torch.no_grad():
        model.eval()
        targets, predicts, eval_masks = [], [], []

        for input, target, timestamp, cond_mask, ob_mask in loader:
            B, T, N, F = input.shape

            input = torch.where(cond_mask == 0, 0, input)
            input = input.permute(0, 2, 1, 3).contiguous().view(B, N, -1)

            predict, _ = model(input, timestamp, prompt_prefix, cond_mask)
            predict = predict.view(B, N, -1, args.output_dim).permute(0, 2, 1, 3).contiguous()

            if args.task != 'prediction':
                cond_mask = torch.concat(
                    (cond_mask, torch.zeros(B, ob_mask.shape[1] - cond_mask.shape[1], N, F, device=cond_mask.device)),
                    dim=1,
                )
                eval_mask = (ob_mask - cond_mask).bool()[..., :args.output_dim]
            else:
                eval_mask = ob_mask[:, -args.predict_len:].bool()[..., :args.output_dim]

            targets.append(target.detach())
            predicts.append(predict.detach())
            eval_masks.append(eval_mask.detach())

        targets = torch.concat(targets, dim=0)
        predicts = torch.concat(predicts, dim=0)
        eval_masks = torch.concat(eval_masks, dim=0)
        predicts = scaler.inverse_transform(predicts)

        mae_recon = rmse_recon = mape_recon = None
        mae_pred = rmse_pred = mape_pred = None

        if args.task in ['all', 'imputation']:
            eval_mask = eval_masks[:, :args.sample_len]
            mae_recon, rmse_recon, mape_recon, _, _ = cal_metrics(
                predicts=predicts[:, :args.sample_len],
                targets=targets[:, :args.sample_len],
                eval_mask=eval_mask,
            )

        if args.task in ['all', 'prediction']:
            eval_mask = eval_masks[:, -args.predict_len:]
            mae_pred, rmse_pred, mape_pred, _, _ = cal_metrics(
                predicts=predicts[:, :args.sample_len],
                targets=targets[:, :args.sample_len],
                eval_mask=eval_mask,
            )

    if save:
        np.savez(os.path.join(LOG_DIR, 'test.npz'),
                 targets=targets.cpu().numpy(),
                 predicts=predicts.cpu().numpy(),
                 mask=eval_masks.cpu().numpy())

    return mae_recon, rmse_recon, mape_recon, mae_pred, rmse_pred, mape_pred


def Train(args, mylogger, model, prompt_prefix, scaler):
    patience_count = 0
    max_epoch = 0 if args.zero_shot else args.epoch

    optim = torch.optim.AdamW([
        {'params': (p for name, p in model.named_parameters() if 'bias' not in name and p.requires_grad),
         'weight_decay': args.weight_decay},
        {'params': (p for name, p in model.named_parameters() if 'bias' in name and p.requires_grad)},
    ], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode='min', factor=0.1, patience=10, min_lr=1e-6,
    )
    loss_fn = torch.nn.L1Loss()

    best_loss = 1e9
    best_model = copy.deepcopy(model.grad_state_dict())

    train_loss_line = {'x': [], 'y': []}
    val_loss_line = {'x': [], 'y': []}

    for epoch in range(max_epoch):
        train_loss = TrainEpoch(train_loader, model, optim, loss_fn, prompt_prefix, scaler, need_step=True)
        train_loss_line['x'].append(epoch)
        train_loss_line['y'].append(train_loss)
        mylogger.info(f"epoch {epoch} train_loss:{train_loss}")

        if epoch % args.val_epoch == 0:
            val_loss = TrainEpoch(val_loader, model, optim, loss_fn, prompt_prefix, scaler, need_step=False)
            val_loss_line['x'].append(epoch)
            val_loss_line['y'].append(val_loss)

            if val_loss < best_loss:
                patience_count = 0
                best_loss = val_loss
                best_model = copy.deepcopy(model.grad_state_dict())
            else:
                patience_count += 1

            if args.nni:
                nni.report_intermediate_result(val_loss)
            mylogger.info(f"[Validation] epoch {epoch} val_loss:{val_loss}")
            scheduler.step(val_loss)

        if epoch % args.test_epoch == 0:
            mae_recon, rmse_recon, mape_recon, mae_pred, rmse_pred, mape_pred = TestEpoch(
                test_loader, model, prompt_prefix, scaler=scaler,
            )
            if args.task in ['all', 'imputation']:
                mylogger.info(f"[Test][imputation] epoch {epoch} mae:{mae_recon} rmse:{rmse_recon} mape:{mape_recon}")
            if args.task in ['all', 'prediction']:
                mylogger.info(f"[Test][prediction] epoch {epoch} mae:{mae_pred} rmse:{rmse_pred} mape:{mape_pred}")

        mylogger.info(f"[Scheduler] epoch {epoch} lr:{optim.param_groups[0]['lr']}")

        if patience_count >= args.patience:
            mylogger.info('early stop')
            break

    if args.nni:
        nni.report_final_result(best_loss)

    model.load_state_dict(best_model, strict=False)
    mae_recon, rmse_recon, mape_recon, mae_pred, rmse_pred, mape_pred = TestEpoch(
        test_loader, model, prompt_prefix, scaler, save=args.save_result,
    )

    if args.task in ['all', 'imputation']:
        mylogger.info(f"[Test][imputation] best model mae:{mae_recon} rmse:{rmse_recon} mape:{mape_recon}")
    if args.task in ['all', 'prediction']:
        mylogger.info(f"[Test][prediction] best model mae:{mae_pred} rmse:{rmse_pred} mape:{mape_pred}")

    draw_loss_line(train_loss_line, val_loss_line, os.path.join(LOG_DIR, 'loss.png'))


def getllm(args):
    if args.model == 'gpt2':
        return GPT2(args.causal, args.lora, args.ln_grad, args.llm_layers)
    if args.model == 'llama3':
        return LLAMA3(args.causal, args.lora, args.ln_grad, args.llm_layers)
    if args.model == 'transformer':
        return Transformer(args.causal, args.lora, args.ln_grad, args.llm_layers)
    raise ValueError(f"unsupported backbone: {args.model}")


if __name__ == '__main__':
    args = InitArgs()

    output_len = args.predict_len
    window_size = args.sample_len + args.predict_len
    if args.task == 'all':
        output_len += args.sample_len
    elif args.task == 'imputation':
        output_len = args.sample_len
        window_size -= args.predict_len

    if args.nni:
        params = nni.get_next_parameter()
        args.node_emb_dim = params['node_emb_dim']
        args.trunc_k = params['trunc_k']

    basemodel = getllm(args)

    train_loader, val_loader, test_loader, scaler, node_num, features, adj_mx, distance_mx = load_data(
        dataset=args.dataset, batch_size=args.batch_size,
        sample_len=args.sample_len, output_len=output_len, window_size=window_size,
        input_dim=args.input_dim, output_dim=args.output_dim,
        train_ratio=args.train_ratio, val_ratio=args.val_ratio,
        data_path=args.data_path, adj_path=args.adj_filename,
        target_strategy=args.target_strategy,
        few_shot=args.few_shot, node_shuffle_seed=args.node_shuffle_seed,
        device=DEVICE,
    )

    prompt_prefix = None
    if args.prompt_prefix is not None:
        tokenizer = basemodel.gettokenizer()
        prompt_prefix = tokenizer(args.prompt_prefix, return_tensors="pt", return_attention_mask=False)
        prompt_prefix = prompt_prefix['input_ids'].to(DEVICE).view(-1, 1)

    LOG_DIR = os.path.join(args.log_root, f'{get_time_str()}_{args.desc}_{random_str()}')
    check_dir(LOG_DIR, mkdir=True)

    logpath = os.path.join(LOG_DIR, 'experiments.log')
    modelpath = os.path.join(LOG_DIR, f'{get_time_str()}_{args.desc}.pth')

    mylogger = getlogger(logpath)
    mylogger.info(args)

    semantic_path = _resolve_local_path('scope-gpt2')
    semantic_tokenizer = GPT2Tokenizer.from_pretrained(semantic_path)
    semantic_llm = GPT2Model.from_pretrained(semantic_path)
    for _, p in semantic_llm.named_parameters():
        p.requires_grad_(False)

    model = LagLLM(
        select_num=args.select_num,
        semantic_tokenizer=semantic_tokenizer, semantic_llm=semantic_llm,
        basemodel=basemodel,
        sample_len=args.sample_len, output_len=output_len,
        input_dim=args.input_dim, output_dim=args.output_dim,
        node_emb_dim=args.node_emb_dim,
        group_dim=args.group_dim, group_num=args.group_num,
        adj_mx=adj_mx, dis_mx=distance_mx,
        use_node_embedding=args.node_embedding,
        dropout=args.dropout, trunc_k=args.trunc_k, t_dim=args.t_dim,
        alpha=args.alpha, mp_layers=args.mp_layers, patch_len=args.patch_len,
    ).to(DEVICE)

    if args.from_pretrained_model is not None:
        model.load(args.from_pretrained_model)

    if args.zero_shot and args.from_pretrained_model is None:
        mylogger.info('Please specify pretrained model when test zero-shot')
        exit()

    mylogger.info(model)
    total_params, total_trainable_params = model.params_num()
    mylogger.info(f'total_params:{total_params}    total_trainable_params:{total_trainable_params}')
    mylogger.info(model.grad_state_dict().keys())

    Train(args, mylogger, model, prompt_prefix, scaler)
    model.save(modelpath)
