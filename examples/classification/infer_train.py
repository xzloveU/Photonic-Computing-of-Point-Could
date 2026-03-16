import __init__
import os, logging, csv, numpy as np
#import os, logging, csv, numpy as np, wandb
from tqdm import tqdm
import torch, torch.nn as nn
from torch import distributed as dist
from torch.utils.tensorboard import SummaryWriter
from openpoints.utils import set_random_seed, save_checkpoint, load_checkpoint, load_checkpoint_inv, resume_checkpoint, setup_logger_dist, \
    cal_model_parm_nums, Wandb
from openpoints.utils import AverageMeter, ConfusionMatrix, get_mious
from openpoints.dataset import build_dataloader_from_cfg
from openpoints.transforms import build_transforms_from_cfg
from openpoints.optim import build_optimizer_from_cfg
from openpoints.scheduler import build_scheduler_from_cfg
# from openpoints.loss import build_criterion_from_cfg
from openpoints.models import build_model_from_cfg
from openpoints.models.layers import furthest_point_sample, fps


def get_features_by_keys(input_features_dim, data):
    if input_features_dim == 3:
        features = data['pos']
    elif input_features_dim == 4:
        features = torch.cat(
            (data['pos'], data['heights']), dim=-1)
        raise NotImplementedError("error")
    return features.transpose(1, 2).contiguous()


def write_to_csv(oa, macc, accs, best_epoch, cfg, write_header=True):
    accs_table = [f'{item:.2f}' for item in accs]
    header = ['method', 'OA', 'mAcc'] + \
        cfg.classes + ['best_epoch', 'log_path', 'wandb link']
    data = [cfg.exp_name, f'{oa:.3f}', f'{macc:.2f}'] + accs_table + [
        str(best_epoch), cfg.run_dir, wandb.run.get_url() if cfg.wandb.use_wandb else '-']
    with open(cfg.csv_path, 'a', encoding='UTF8', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerow(data)
        f.close()


def print_cls_results(oa, macc, accs, epoch, cfg):
    s = f'\nClasses\tAcc\n'
    for name, acc_tmp in zip(cfg.classes, accs):
        s += '{:10}: {:3.2f}%\n'.format(name, acc_tmp)
    s += f'E@{epoch}\tOA: {oa:3.2f}\tmAcc: {macc:3.2f}\n'
    logging.info(s)


def main(gpu, cfg, profile=False):
    if cfg.distributed:
        if cfg.mp:
            cfg.rank = gpu
        dist.init_process_group(backend=cfg.dist_backend,
                                init_method=cfg.dist_url,
                                world_size=cfg.world_size,
                                rank=cfg.rank)
        dist.barrier()
    # logger
    setup_logger_dist(cfg.log_path, cfg.rank, name=cfg.dataset.common.NAME)
    if cfg.rank == 0 :
        Wandb.launch(cfg, cfg.wandb.use_wandb)
        writer = SummaryWriter(log_dir=cfg.run_dir)
    else:
        writer = None
    set_random_seed(cfg.seed + cfg.rank, deterministic=cfg.deterministic)
    torch.backends.cudnn.enabled = True
    logging.info(cfg)

    if not cfg.model.get('criterion_args', False):
        cfg.model.criterion_args = cfg.criterion_args
    model = build_model_from_cfg(cfg.model).to(cfg.rank)
    model_size = cal_model_parm_nums(model)
    logging.info(model)
    logging.info('Number of params: %.4f M' % (model_size / 1e6))
    # criterion = build_criterion_from_cfg(cfg.criterion_args).cuda()
    if cfg.model.get('in_channels', None) is None:
        cfg.model.in_channels = cfg.model.encoder_args.in_channels

    if cfg.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        logging.info('Using Synchronized BatchNorm ...')
    if cfg.distributed:
        torch.cuda.set_device(gpu)
        model = nn.parallel.DistributedDataParallel(
            model.cuda(), device_ids=[cfg.rank], output_device=cfg.rank)
        logging.info('Using Distributed Data parallel ...')

    # optimizer & scheduler
    optimizer = build_optimizer_from_cfg(model, lr=cfg.lr, **cfg.optimizer)
    scheduler = build_scheduler_from_cfg(cfg, optimizer)

    # build dataset
    val_loader = build_dataloader_from_cfg(cfg.get('val_batch_size', cfg.batch_size),
                                           cfg.dataset,
                                           cfg.dataloader,
                                           datatransforms_cfg=cfg.datatransforms,
                                           split='val',
                                           distributed=cfg.distributed
                                           )
    logging.info(f"length of validation dataset: {len(val_loader.dataset)}")
    test_loader = build_dataloader_from_cfg(cfg.get('val_batch_size', cfg.batch_size),
                                            cfg.dataset,
                                            cfg.dataloader,
                                            datatransforms_cfg=cfg.datatransforms,
                                            split='test',
                                            distributed=cfg.distributed
                                            )
    num_classes = val_loader.dataset.num_classes if hasattr(
        val_loader.dataset, 'num_classes') else None
    num_points = val_loader.dataset.num_points if hasattr(
        val_loader.dataset, 'num_points') else None
    # if num_classes is not None:
    #     assert cfg.num_classes == num_classes
    logging.info(f"number of classes of the dataset: {num_classes}, "
                 f"number of points sampled from dataset: {num_points}, "
                 f"number of points as model input: {cfg.num_points}")
    cfg.classes = cfg.get('classes', None) or val_loader.dataset.classes if hasattr(
        val_loader.dataset, 'classes') else None or np.range(num_classes)
    validate_fn = eval(cfg.get('val_fn', 'validate'))

    # optionally resume from a checkpoint
    if cfg.pretrained_path is not None:
        if cfg.mode == 'resume':
            resume_checkpoint(cfg, model, optimizer, scheduler,
                              pretrained_path=cfg.pretrained_path)
            macc, oa, accs, cm = validate_fn(model, val_loader, cfg)
            print_cls_results(oa, macc, accs, cfg.start_epoch, cfg)
        else:
            if cfg.mode == 'test':
                # test mode
                epoch, best_val = load_checkpoint(
                    model, pretrained_path=cfg.pretrained_path)
                macc, oa, accs, cm = validate_fn(model, test_loader, cfg)
                print_cls_results(oa, macc, accs, epoch, cfg)
                return True
            elif cfg.mode == 'val':
                # validation mode
                epoch, best_val = load_checkpoint(model, cfg.pretrained_path)
                macc, oa, accs, cm = validate_fn(model, val_loader, cfg)
                print_cls_results(oa, macc, accs, epoch, cfg)
                return True
            elif cfg.mode == 'finetune':
                # finetune the whole model
                logging.info(f'Finetuning from {cfg.pretrained_path}')
                load_checkpoint(model, cfg.pretrained_path)
            elif cfg.mode == 'finetune_encoder':
                # finetune the whole model
                logging.info(f'Finetuning from {cfg.pretrained_path}')
                load_checkpoint(model.encoder, cfg.pretrained_path)
            elif cfg.mode == 'finetune_encoder_inv':
                # finetune the whole model
                logging.info(f'Finetuning from {cfg.pretrained_path}')
                load_checkpoint_inv(model.encoder, cfg.pretrained_path)
    else:
        logging.info('Training from scratch')
    train_loader = build_dataloader_from_cfg(cfg.batch_size,
                                             cfg.dataset,
                                             cfg.dataloader,
                                             datatransforms_cfg=cfg.datatransforms,
                                             split='train',
                                             distributed=cfg.distributed,
                                             )
    logging.info(f"length of training dataset: {len(train_loader.dataset)}")


    pretrained_path = '/root/PointCloudMamba-main/log/modelnet40ply2048/train_new2/checkpoint/modelnet40ply2048-train-PCM_reg2-ngpus1-seed2274-20251214-200148-Q99QDAhE8HV4b6b8vdMU5R_ckpt_latest.pth'
    pretrained_path = '/root/PointCloudMamba-main/log/modelnet40ply2048/train_new2_add_exp1/checkpoint/modelnet40ply2048-train-PCM_reg2_addexp1-ngpus1-seed5624-20260118-193005-gX5hKpFxw5vKnnLNz2Cc5N_ckpt_latest.pth'
    pretrained_path = '/root/PointCloudMamba-main/log/modelnet40ply2048/modelnet40ply2048-train-PCM_reg2_addexp1-ngpus1-seed3102-20260118-200616-myP32YMpBf4VZNxVDb3EA3/checkpoint/modelnet40ply2048-train-PCM_reg2_addexp1-ngpus1-seed3102-20260118-200616-myP32YMpBf4VZNxVDb3EA3_ckpt_latest.pth'
    
    pretrained_path = '/root/PointCloudMamba-main/log/modelnet40ply2048/train_new_add_exp1000/checkpoint/modelnet40ply2048-train-PCM_reg2_addexp2-ngpus1-seed7657-20260123-203743-V3vaavnAV7G9vXbS767FuW_ckpt_best.pth'
    pretrained_path = '/root/PointCloudMamba-main/log/modelnet40ply2048/modelnet40ply2048-train-PCM_reg2_addexp2-ngpus1-seed4703-20260123-211938-UMFpRTWvGQbp7udzUwmbip/checkpoint/modelnet40ply2048-train-PCM_reg2_addexp2-ngpus1-seed4703-20260123-211938-UMFpRTWvGQbp7udzUwmbip_ckpt_latest.pth'
    load_checkpoint(model, pretrained_path=pretrained_path)
    torch.save(model, os.path.join(os.path.split(pretrained_path)[0], 'complete_model.pth'))

    
    model.zero_grad()
    val_loss = validate_fn(
                model, val_loader, cfg)
            
    print('val_loss',val_loss)




from matplotlib import cm
import matplotlib.pyplot as plt

def calculate_distance_error(colors, z_max=1):
    """
    根据颜色计算距离误差。
    
    Args:
        colors (numpy.ndarray): 颜色数组，形状为 (n, 4)，其中 4 为 RGBA。
        z_max (float): z 坐标的最大值，用于归一化。
        
    Returns:
        numpy.ndarray: 距离误差数组，形状为 (n,)。
    """
    # 创建与颜色映射相同的归一化器和颜色映射
    norm = plt.Normalize(vmin=0, vmax=z_max)
    coolwarm = cm.coolwarm

    # 找到对于每个颜色的 z 值
    z_values = []
    for color in colors:
        # 将新值添加到数组的末尾
        color = np.append(color, 1)
        diff = np.linalg.norm(coolwarm(np.linspace(0, 1, 256)) - color, axis=1)
        z_normalized = np.argmin(diff) / 255.0
        z_values.append(z_normalized * z_max)

    z_values = np.array(z_values)
    return z_values



@torch.no_grad()
def validate(model, val_loader, cfg):
    model.eval()  # set model to eval mode
    # cm = ConfusionMatrix(num_classes=cfg.num_classes)
    npoints = cfg.num_points
    pbar = tqdm(enumerate(val_loader), total=val_loader.__len__())

    diff_z = 66.9

    Threshold_v= 3/diff_z
    # Threshold_v= 10/diff_z

    valid_loss = 0
    valid_mae_loss = 0
    valid_rmse_loss = 0
    total_time = []

    acc_num = 0
    total_num = 0
    for idx, data in pbar:
        for key in data.keys():
            data[key] = data[key].cuda(non_blocking=True)

        # 创建开始和结束的事件对象
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        # 开始事件计时
        start_event.record()

        target = data['y']
        points = data['x']
        points = points[:, :npoints]
        data['pos'] = points[:, :, :3].contiguous()
        data['x'] = points[:, :, :cfg.model.in_channels].transpose(1, 2).contiguous()
        logits = model(data)
        logits_cpu = logits.cpu().numpy()
        # 结束事件计时
        end_event.record()

        # 等待所有CUDA操作完成
        torch.cuda.synchronize()

        # 计算耗时
        elapsed_time_ms = start_event.elapsed_time(end_event)

        total_time.append(elapsed_time_ms)
        criterion = nn.MSELoss()

        criterion_mae = nn.L1Loss()  # MAE Loss

        loss = criterion(logits, target)

        loss_rmse = torch.sqrt(loss)
        loss_mae = criterion_mae(logits, target)

        target_z = calculate_distance_error(target.cpu().numpy(), z_max=1)
        pred_z = calculate_distance_error(logits.cpu().numpy(), z_max=1)
        # 计算距离差
        distance_diff = np.abs(target_z - pred_z)

        # 找出距离差大于0.1的项目
        cal_acc_num = np.sum(distance_diff < Threshold_v)

        acc_num += cal_acc_num
        total_num += target_z.shape[0]
        valid_loss +=loss

        valid_mae_loss += loss_mae

        valid_rmse_loss += loss_rmse
    print('infer time:',np.mean(np.array(total_time[1:-1]) )/240,' ms')
    print('acc:',acc_num/total_num)
    print('mse:',valid_loss/idx)
    print('mae:',valid_mae_loss/idx)
    print('rmse:',valid_rmse_loss/idx)
    return valid_loss/idx
