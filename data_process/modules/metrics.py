import numpy as np 
import pandas as pd
import scipy as sc 
import matplotlib.pyplot as plt
import sys
import os

from scipy.stats import spearmanr
from scipy.stats import pearsonr
from scipy.ndimage import gaussian_filter

def get_corr_metric(chess_data, ref_maps, corr_fun=pearsonr, mask_maps=None):
    metric_map = np.zeros(chess_data.shape[:2])
    chess_data_vec, ref_maps_vec = chess_data.reshape(chess_data.shape[:2]+(-1,)), ref_maps.reshape(ref_maps.shape[:2]+(-1,))
    for i in range(chess_data_vec.shape[0]):
        for j in range(chess_data_vec.shape[1]):
            if mask_maps is None:
                stat, p = corr_fun(chess_data_vec[i, j, :], ref_maps_vec[0, j, :])
            else:
                
                mask_maps_vec = mask_maps.reshape(mask_maps.shape[:2]+(-1,))
                mask_maps_vec = mask_maps_vec[np.zeros(chess_data_vec.shape[0], dtype=int)] ## 1x15x.... -> 30x15x...
                # print(mask_maps_vec)
                # print(mask_maps_vec.shape, chess_data_vec.shape)
                if mask_maps_vec[i, j, :].sum() >= 2:
                    stat, p = corr_fun(chess_data_vec[i, j, mask_maps_vec[i, j, :]],
                                    ref_maps_vec[0, j, mask_maps_vec[i, j, :]])
                else:
                    stat, p = 0, 1
            metric_map[i, j] = stat
    return metric_map


def calculate_stat(data_maps, acc_map, corr_fun):
    assert data_maps.shape == acc_map.shape, f"Error, data_maps |{data_maps.shape}|"\
                                             f" and  acc_map |{acc_map.shape}|should have the same shape"
    corr_list = []
    p_value_list = []
    for i in range(data_maps.shape[1]):
        stat, p_value = corr_fun(data_maps[:, i], acc_map[:, i])
        corr_list += [stat]
        p_value_list += [p_value]
        
    p_array = np.asarray(p_value_list)
    corr_array = np.asarray(corr_list)
    return corr_array, p_array


def plot_corr_bar(corr_array, p_array, p0=0.05):
    N = corr_array.shape[0]
    plt.bar(range(0, N),(corr_array*(p_array < p0)), label='Significat corr')
    plt.bar(range(0, N),corr_array, alpha=0.5, label='Corr')
    # plt.scatter(np.asarray(range(0, N)), (corr_array*(p_array < p0)), label='(p>p0)*corr')
    # plt.scatter(range(0, 15), p_array < 0.05, marker='*')
    plt.xticks(range(0, N), range(1, N+1))
    plt.xlabel('Puzzles')
    plt.ylabel("Corr")
    # plt.legend(['Significat corr', 'Corr', '(p_value > p0) * corr'])
    plt.legend()
    # plt.title(f"Significant {cor_fun.__name__} correlation")
    
    
def calculate_metric(metric_data, imp_map):
    metric_map = imp_map.reshape((1,) + imp_map.shape) * metric_data
    metric = metric_map.sum(-1).sum(-1)
    return metric





# Heatmaps

def get_raw_heatmap(list_array_point, img_size, img_coord_origin=[0, 0]):
    size_w, size_h = img_size
    x0, y0 = img_coord_origin

    array_image = np.zeros((size_h, size_w))
    for i, array_point in enumerate(list_array_point):
        x = int(array_point[0])
        y = int(array_point[1])
        # print(i, y, x, array_image.shape)
        # Check if the point is inside the image and add it to the heatmap
        if y0 <= y and y < y0+ array_image.shape[0] and x0 <= x and x < x0+array_image.shape[1]:
            array_image[y-y0, x-x0] += 1

    return array_image

def smooth_gaussian(array_image, radius, pre_normalize=None, post_normalize='max', clip=True, truncate=4.0):
    std_guass = radius/truncate
    frame_rate=1/60


    if pre_normalize not in  [None, 'none', 'no']:
        if pre_normalize in ['max']:
            array_image /=array_image.max()
        elif pre_normalize in ['sum']:
            array_image /=array_image.sum()
        else:
            array_image = array_image/(pre_normalize/frame_rate)

    array_image = gaussian_filter(array_image, std_guass, mode='constant', cval=0)
    
    
    if post_normalize not in  [None, 'none', 'no']:
        if post_normalize in ['max']:
            array_image /=array_image.max()
        elif post_normalize in ['sum']:
            array_image /=array_image.sum()
        else:
            array_image = array_image/(post_normalize/frame_rate)
    if clip:
        array_image = np.clip(array_image, 0, 1)
    return array_image


def generate_gaussian(list_array_point, img_size, radius, color_th=0.1):
    std_guass = radius / 4
    size_x, size_y = img_size

    array_image = np.zeros((size_x, size_y))
    for i, array_point in enumerate(list_array_point):
        x = int(array_point[0])
        y = int(array_point[1])
        # Check if the point is inside the image and add it to the heatmap

        if 0 <= y and y < array_image.shape[0] and 0 <= x and x < array_image.shape[1]:
            array_image[y, x] += 1

    # array_image = array_image/array_image.max()
    # array_image = array_image/(500/16.66666)
    # print(array_image.max())
    
    array_image = gaussian_filter(array_image, std_guass, mode='constant', cval=0)
    # print(array_image.max())
    array_image /=array_image.max()
    # array_image /= (len(list_array_point)*color_th)
    # array_image = np.clip(array_image, 0, 1)


    return array_image