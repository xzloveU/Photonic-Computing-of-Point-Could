import torch
from serialization import Point
import numpy as np
import pickle
import os
import torch
import pandas as pd
from tqdm import tqdm 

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
    root_path = '/root/code/5m'
    save_dir = root_path+'_csv'
    os.makedirs(save_dir,exist_ok=True)
    files = os.listdir(root_path)
    for file_name in tqdm(files):
        

        with open(root_path+'/'+file_name, 'rb') as f:
            data = pickle.load(f)
        # data 就是你pkl中的对象（数组、字典、列表、类对象等）
        batch_np =  np.expand_dims(data['x'], axis=0)
    
        expanded_data = batch_np
        # 转置数组，交换第一个和第二个维度
        transposed_data = np.transpose(expanded_data, (0, 2, 1))
        p = torch.from_numpy(expanded_data) 
        x = torch.from_numpy(transposed_data) 
        # print('p size',p.size(),'x size',x.size(),p) #p size torch.Size([1, 2048, 3]) x size torch.Size([1, 3, 2048])
        order='xyz'
        grid_size=0.2
        x_res = None
        layers_outputs =[]
        p = serialization(p, x, x_res=x_res, order=order,
                                    layers_outputs=layers_outputs,
                                    grid_size=grid_size)
        print('p size',p.size())    
        p1 = p.reshape(-1)      

        print(p1.shape)
        p1 = p.reshape(-1).cpu().numpy()  # 确保在 CPU
        df = pd.DataFrame([p1])           # 一行，shape: (1, 30000)
        df.to_csv(save_dir+'/'+file_name.split('.')[0]+'.csv', index=False, header=None)
                
    #     exec()
    #     order_p.append(p)
    # # 使用 np.concatenate
    # combined_along_rows_concat = np.concatenate(order_p, axis=1)
    # print('combined_along_rows_concat',combined_along_rows_concat.shape)
    # # 将数组保存为数组格式
    # np.savetxt('order_array_x.txt', combined_along_rows_concat[0][:,0], fmt='%.3f')
    # np.savetxt('order_array_y.txt', combined_along_rows_concat[0][:,1], fmt='%.3f')
    # np.savetxt('order_array_z.txt', combined_along_rows_concat[0][:,2], fmt='%.3f')
