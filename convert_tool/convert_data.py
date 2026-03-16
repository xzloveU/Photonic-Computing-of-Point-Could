import torch
from serialization import Point
import numpy as np




def serialization(pos, feat, x_res=None, order="z", layers_outputs=[], grid_size=0.02):
    bs, n_p, _ = pos.size()
    if not isinstance(order, list):
        order = [order]

    scaled_coord = pos / grid_size
    grid_coord = torch.floor(scaled_coord).to(torch.int64)
    min_coord = grid_coord.min(dim=1, keepdim=True)[0]
    grid_coord = grid_coord - min_coord

    batch_idx = torch.arange(0, pos.shape[0], 1.0).unsqueeze(1).repeat(1, pos.shape[1]).to(torch.int64).to(pos.device)

    point_dict = {'batch': batch_idx.flatten(), 'grid_coord': grid_coord.flatten(0, 1), }
    point_dict = Point(**point_dict)
    point_dict.serialization(order=order)

    order = point_dict.serialized_order
    inverse_order = point_dict.serialized_inverse
    pos = pos.flatten(0, 1)[order].reshape(bs, n_p, -1).contiguous()
    return pos


if __name__=='__main__':
    # p torch.Size([32, 1024, 3]) x torch.Size([32, 3, 1024])

    # 使用 numpy 的 loadtxt 函数读取数据文件
    data = np.loadtxt('/root/code/5m.txt')

    ####数据归一化
    data[:,0] =(data[:,0]-np.min(data[:,0]))/(np.max(data[:,0])-np.min(data[:,0])) 
    data[:,1] =(data[:,1]-np.min(data[:,1]))/(np.max(data[:,1])-np.min(data[:,1])) 
    data[:,2] =(data[:,2]-np.min(data[:,2]))/(np.max(data[:,2])-np.min(data[:,2])) 

    # 定义批次大小
    batch_size = 1024*2

    # 计算完整批次的数量
    num_batches = data.shape[0] // batch_size

    # 剩余数据的数量
    remainder = data.shape[0] % batch_size

    # 使用numpy的split函数
    batches = np.array_split(data[:num_batches*batch_size], num_batches)
    # 如果有剩余的数据，将它们作为一个额外的批次
    if remainder > 0:
        batches.append(data[num_batches*batch_size:])

    order_p = []
    for batch in batches:
        batch_np = np.array([batch])
        expanded_data = batch_np
        # 转置数组，交换第一个和第二个维度
        transposed_data = np.transpose(expanded_data, (0, 2, 1))
        p = torch.from_numpy(expanded_data) 
        x = torch.from_numpy(transposed_data) 
        print('p size',p.size(),'x size',x.size(),p)
        order='xyz'
        grid_size=0.2
        x_res = None
        layers_outputs =[]
        p = serialization(p, x, x_res=x_res, order=order,
                                    layers_outputs=layers_outputs,
                                    grid_size=grid_size)
        print(p.shape,p)
        exec()
        order_p.append(p)
    # 使用 np.concatenate
    combined_along_rows_concat = np.concatenate(order_p, axis=1)
    print('combined_along_rows_concat',combined_along_rows_concat.shape)
    # 将数组保存为数组格式
    np.savetxt('order_array_x.txt', combined_along_rows_concat[0][:,0], fmt='%.3f')
    np.savetxt('order_array_y.txt', combined_along_rows_concat[0][:,1], fmt='%.3f')
    np.savetxt('order_array_z.txt', combined_along_rows_concat[0][:,2], fmt='%.3f')
