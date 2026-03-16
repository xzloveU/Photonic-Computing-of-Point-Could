import numpy as np
import open3d as o3d
import random
import time
import os
import pickle
from tqdm import tqdm
from matplotlib import cm
import matplotlib.pyplot as plt

def rand_num(min_val, max_val):
    """
    Function to generate a random number between min_val and max_val.
    """
    if min_val > max_val:
        print("min_val should be less than max_val")
        return 0
    return random.randint(min_val, max_val)



def assign_color_based_on_position(points, z_max=1):
    """根据点的位置分配颜色."""
    # 归一化 z 坐标，范围为 [0, 1]
    norm = plt.Normalize(vmin=0, vmax=z_max)
    # 使用热力图颜色映射（例如 'plasma'）
    coolwarm = cm.coolwarm
    colors = coolwarm(norm(points[:, 2]))
    return colors

def main():
    input_file = "5m.txt"
    if not os.path.isfile(input_file):
        print("Fail to read data!")
        return False
    
    
    # Read the point cloud data from the text file
    point_cloud = []
    with open(input_file, 'r') as file:
        for line in file:
            x, y, z = map(float, line.strip().split())
            point_cloud.append([x, y, z])
    
    cloud = np.array(point_cloud)
    # 等间隔采样，每隔 2 行采样一次
    step = 10
    cloud = cloud[::step]
    print(np.min(cloud[:,0]),np.max(cloud[:,0]))
    print(np.min(cloud[:,1]),np.max(cloud[:,1]))
    print(np.min(cloud[:,2]),np.max(cloud[:,2]))

    print('diff_z',np.max(cloud[:,2])-np.min(cloud[:,2]))
    ####数据归一化
    cloud[:,0] =(cloud[:,0]-np.min(cloud[:,0]))/(np.max(cloud[:,0])-np.min(cloud[:,0])) 
    cloud[:,1] =(cloud[:,1]-np.min(cloud[:,1]))/(np.max(cloud[:,1])-np.min(cloud[:,1])) 
    cloud[:,2] =(cloud[:,2]-np.min(cloud[:,2]))/(np.max(cloud[:,2])-np.min(cloud[:,2])) 

    print(np.min(cloud[:,0]),np.max(cloud[:,0]))
    print(np.min(cloud[:,1]),np.max(cloud[:,1]))
    print(np.min(cloud[:,2]),np.max(cloud[:,2]))

    # 给点云分配颜色
    colors_normal = assign_color_based_on_position(cloud)

    print('colors',colors_normal.shape)
    print('cloud',cloud.shape)   
    cloud_size = len(cloud)

    print(cloud_size)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(cloud)
    
    # Build the KDTree
    kdtree = o3d.geometry.KDTreeFlann(pc)
    
    # K = 10000  # Number of nearest neighbors to search
    # N = 3000   # Number of random points to generate
    K = 512  # Number of nearest neighbors to search
    N = cloud_size   # Number of random points to generate
    
    # Seed random number generator
    random.seed(time.time())
    
    num = 0
    for k in tqdm(range(N)):
        # Get the search point
        search_point = pc.points[num]
        # print(search_point)
        # Perform the K nearest neighbor search
        # [k, idx, _] = kdtree.search_knn_vector_3d(search_point, K)
        [_, idx, _] = kdtree.search_knn_vector_3d(search_point, K)        
        # Generate random colors
        random_color_r = int(255 * (1024 * random.random() / (random.random() + 1.0)))
        random_color_g = int(255 * (1024 * random.random() / (random.random() + 1.0)))
        random_color_b = int(255 * (1024 * random.random() / (random.random() + 1.0)))
        
        # Create a new point cloud with the searched points and assign colors
        colored_cloud = o3d.geometry.PointCloud()
        colored_cloud.points = o3d.utility.Vector3dVector(np.asarray(pc.points)[idx])
        colors = [[random_color_r/255.0, random_color_g/255.0, random_color_b/255.0] for i in range(K)]
        colored_cloud.colors = o3d.utility.Vector3dVector(colors)


        input_x = np.asarray(pc.points)[idx]
        # input_y = search_point
        # print(input_y.shape)
        input_y = np.array(colors_normal[num][:3]) 
        # print(input_y.shape)
        # exec()

        # print(input_x.shape,input_y.shape)
        selected_points_dict ={'x':input_x,'y':input_y}
        # 使用 pickle 保存点云的数据
        with open(f"./5m/{k}.pkl", "wb") as f:
            pickle.dump(selected_points_dict, f)

        # # 转换为 NumPy 数组
        # idx_numpy_array = np.asarray(idx)
        # print("Converted NumPy array:", idx_numpy_array.shape)
        # print(type(idx))
        # # Save the point cloud
        # o3d.io.write_point_cloud(f"./test_res/{k}.pcd", colored_cloud)
        # print(100*'>',k)
        # Update the index for the next point
        num = int(num + (cloud_size / N))
        # print(num)
        # exec()
    
if __name__ == "__main__":
    main()


    