import numpy as np


from modules.processing import get_last_samples_idx, get_first_samples_idx
from tqdm import tqdm



### print auxiliary function 
def feature_key_to_str(feature_key, special_dict={'discrete': '(discrete)' }, sep='_'):
    
    replace_dict = {'n': 'num.', 'u': 'unique', 'num': 'num.', 't': 'by time'}
    
    feature_words = feature_key.split(sep)
    
    # main proc    
    for i in range(len(feature_words)):
        if feature_words[i] in replace_dict:
            feature_words[i] = replace_dict[feature_words[i]]
            
    #post proc
    if feature_words[-1] in special_dict.keys():
        feature_words[-1] = special_dict[feature_words[-1]]
    
    #The last proc
    feature_words[0] =  feature_words[0][0].upper() + feature_words[0][1:] 
    feature_str = ' '.join(feature_words)
    return feature_str
    


### Crop time functions
def crop_time(full_data, crop_time=10, crop_last=True, verbose=0):
    """
    crop_time:  in seconds 
    crop_last:  True for crop last crop_time seconds, 
                and False for crop first  crop_time seconds
    """
    sub_N, puzzle_N = 30, 15
    out_data = [[None]*puzzle_N for i in range(sub_N)]
    for i in range(len(full_data)):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            
            if crop_last:
                crop_id = get_last_samples_idx(df_arr, crop_time*1000, t_id=0, verbose=verbose)
                df_arr_out = df_arr[crop_id:, :]
            else:
                crop_id = get_first_samples_idx(df_arr, crop_time*1000, t_id=0, verbose=verbose)
                df_arr_out = df_arr[:crop_id+1, :]
            out_data[i][j] = df_arr_out  
            
    return out_data




## approximate features 
def check_time_by_diff_post_wrong(timestamp_vector, stair_signal):
    # ._._._|'^'^'
    # point + duration 
    diff_arr = np.concat([np.array([1]), np.diff(np.array(stair_signal))])
    nonzero_idx = np.nonzero(diff_arr)[0]
    deltas = timestamp_vector[nonzero_idx[1:].tolist() + [-1]] - timestamp_vector[nonzero_idx[:]]
    return deltas
def check_time_by_diff_pre_wrong(timestamp_vector, stair_signal):
    # ._._.|^'^'^'
    # duration + point
    diff_arr = np.concat([np.diff(np.array(stair_signal)), np.array([1])])
    nonzero_idx = np.nonzero(diff_arr)[0]
    deltas = timestamp_vector[nonzero_idx] - timestamp_vector[[0] + nonzero_idx[:-1].tolist()]
    return deltas


def check_time_by_diff(timestamp_vector, stair_signal):
    extended_triggers = np.concat([np.array([1]), np.diff(np.array(stair_signal)), np.array([1]),])
    b_idx, e_idx = np.nonzero(extended_triggers[:-1])[0], np.nonzero(extended_triggers[1:])[0]
    deltas = timestamp_vector[e_idx] - timestamp_vector[b_idx]
    return deltas


## feature functions 
def get_total_duration(full_data):
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            out_data[i, j] = (df_arr[-1, 0] - df_arr[0, 0]).astype(int)     
    return out_data

    

def get_tot_num_of_fixations(full_data):
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            out_data[i, j] = len(np.unique(df_arr[:, -1]))
            
    return out_data



### 

def get_fixation_duration(full_data):
    """
    step_type: 'post' or 'pre'
    """
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            fix_times = check_time_by_diff(df_arr[:, 0], df_arr[:, -1])  
            out_data[i, j] = fix_times.sum()
    return out_data


def get_fixation_duration_wrong(full_data, step_type='post'):
    """
    step_type: 'post' or 'pre'
    """
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            if step_type.lower() == 'post':
                fix_times = check_time_by_diff_post_wrong(df_arr[:, 0], df_arr[:, -1]) 
            elif step_type.lower() == 'pre':
                fix_times = check_time_by_diff_pre_wrong(df_arr[:, 0], df_arr[:, -1]) 
            else:
                raise Exception(f"Error! step_type.lower() should be in ['post', 'pre'], but got {step_type.lower()}")
                
            out_data[i, j] = fix_times.sum()
            
    return out_data



def get_mean_fixation_duration(full_data):
    """
    step_type: 'post' or 'pre'
    """
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            fix_times = check_time_by_diff(df_arr[:, 0], df_arr[:, -1]) 
            out_data[i, j] = fix_times.mean()
            
    return out_data


def get_path_distance(full_data, inside_board=False):
    """
    """
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            if inside_board:
                mask = ((df_arr[:,-3] != -1) * (df_arr[:,-2] != -1)).astype(bool)
                # if mask.size != mask.sum():
                #     print(mask.shape, mask.sum(), (i, j))
                df_arr = df_arr[mask]
                
            diff_arr = np.concat([np.array([1]), np.diff(df_arr[:, -1])])
            nonzero_idx = np.nonzero(diff_arr)[0] 
            fix_diff_points = df_arr[nonzero_idx]
            diff_arr = np.sqrt(((fix_diff_points[1:] - fix_diff_points[:-1])**2)[:, [-3, -2]].sum(-1))
            out_data[i, j] = diff_arr.sum()
            
    return out_data

def get_mean_path_distance(full_data, inside_board=False):
    """
    """
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            if inside_board:
                mask = ((df_arr[:,-3] != -1) * (df_arr[:,-2] != -1)).astype(bool)
                df_arr = df_arr[mask]
                
            diff_arr = np.concat([np.array([1]), np.diff(df_arr[:, -1])])
            nonzero_idx = np.nonzero(diff_arr)[0] 
            fix_diff_points = df_arr[nonzero_idx]
            diff_arr = np.sqrt(((fix_diff_points[1:] - fix_diff_points[:-1])**2)[:, [-3, -2]].sum(-1))
            out_data[i, j] = diff_arr.mean()
            
    return out_data


def get_n_unique_visited_cells(full_data, xy_idx_pair=[-3, -2], inside_board=False):
    """
    """
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            if inside_board:
                mask = ((df_arr[:,-3] != -1) * (df_arr[:,-2] != -1)).astype(bool)
                df_arr = df_arr[mask]
                
            id_coords = df_arr[:, xy_idx_pair[0]] + 8*df_arr[:, xy_idx_pair[1]]
            out_data[i, j] = np.unique(id_coords).shape[0]
            
    return out_data

def get_n_visited_cells(full_data, xy_idx_pair=[-3, -2], inside_board=False):
    """
    """
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            if inside_board:
                mask = ((df_arr[:,-3] != -1) * (df_arr[:,-2] != -1)).astype(bool)
                df_arr = df_arr[mask]
            id_coords = df_arr[:, xy_idx_pair[0]] + 8*df_arr[:, xy_idx_pair[1]]
             
            out_data[i, j] = (np.diff(id_coords) != 0).sum() + 1
            
    return out_data

def get_n_unique_revisited_cells(full_data, xy_idx_pair=[-3, -2], inside_board=False):
    """
    """
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            if inside_board:
                mask = ((df_arr[:,-3] != -1) * (df_arr[:,-2] != -1)).astype(bool)
                df_arr = df_arr[mask]
                
            id_coords = df_arr[:, xy_idx_pair[0]] + 8*df_arr[:, xy_idx_pair[1]]
            unique_arr, counts_arr = np.unique_counts(id_coords)
            
            revisited_mask = counts_arr > 1
            out_data[i, j] = revisited_mask.sum()
    return out_data
    





def get_average_fixation_time_per_cell(full_data, xy_idx_pair=[1, 2], step_type='post', inside_board=True):
    """
    """
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            if inside_board:
                mask = ((df_arr[:,-3] != -1) * (df_arr[:,-2] != -1)).astype(bool)
                df_arr = df_arr[mask]
            id_coords = df_arr[:, xy_idx_pair[0]] + 8*df_arr[:, xy_idx_pair[1]]

            fix_times = check_time_by_diff(df_arr[:, 0], df_arr[:, -1])
            
            unique_fix = np.unique(df_arr[:, -1])
            cell_num = np.zeros_like(unique_fix)
            for idx, fix_num in enumerate(unique_fix):
                cell_num[idx] = (np.diff(id_coords[df_arr[:, -1] == fix_num]) != 0).sum() + 1
    
            # print(fix_times.shape, cell_num.shape) 
            out_data[i, j] = np.mean(fix_times / cell_num)
            
    return out_data
 
def get_average_fixation_time_per_unique_cell(full_data, xy_idx_pair=[1, 2], step_type='post', inside_board=True):
    """
    """
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            if inside_board:
                mask = ((df_arr[:,-3] != -1) * (df_arr[:,-2] != -1)).astype(bool)
                df_arr = df_arr[mask]
            id_coords = df_arr[:, xy_idx_pair[0]] + 8*df_arr[:, xy_idx_pair[1]]
            
            fix_times = check_time_by_diff(df_arr[:, 0], df_arr[:, -1])
            
            unique_fix = np.unique(df_arr[:, -1])
            cell_num = np.zeros_like(unique_fix)
            for idx, fix_num in enumerate(np.unique(df_arr[:, -1])):
                cell_num[idx] = np.unique(id_coords[df_arr[:, -1] == fix_num]).size
    
            out_data[i, j] = np.mean(fix_times / cell_num)
            
    return out_data



def get_n_fixations_per_unique_cells(full_data, xy_idx_pair=[1, 2], inside_board=False):
    """
    """
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            if inside_board:
                mask = ((df_arr[:,-3] != -1) * (df_arr[:,-2] != -1)).astype(bool)
                df_arr = df_arr[mask]
                
            id_coords = df_arr[:, xy_idx_pair[0]] + 8*df_arr[:, xy_idx_pair[1]]
            unique_cells = np.unique(id_coords)
            fix_per_u_cell = np.zeros_like(unique_cells)  
            for idx, cell in enumerate(unique_cells):
                fix_per_u_cell[idx] = np.unique(df_arr[id_coords == cell][:, -1]).size
                 
            
            
            out_data[i, j] = fix_per_u_cell.sum()
            
    return out_data


def get_n_fixations_per_cells(full_data, xy_idx_pair=[1, 2], inside_board=False):
    """
    """
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            if inside_board:
                mask = ((df_arr[:,-3] != -1) * (df_arr[:,-2] != -1)).astype(bool)
                df_arr = df_arr[mask]
                
            id_coords = df_arr[:, xy_idx_pair[0]] + 8*df_arr[:, xy_idx_pair[1]]
            unique_cells = np.unique(id_coords)
            fix_per_u_cell = np.zeros_like(unique_cells)  
            for idx, cell in enumerate(unique_cells):
                fix_per_u_cell[idx] = np.unique(df_arr[id_coords == cell][:, -1]).size
                 
            
            
            out_data[i, j] = fix_per_u_cell.sum()
            
    return out_data



# def get_mean_n_fixations_per_unique_cells(full_data, xy_idx_pair=[-3, -2], inside_board=True):
#     """
#     """
#     out_data = np.zeros([30, 15]) - 1
#     for i in tqdm(range(len(full_data))):
#         for j in range(len(full_data[i])):
#             df_arr = full_data[i][j]
#             id_coords = df_arr[:, xy_idx_pair[0]] + 8*df_arr[:, xy_idx_pair[1]]
            
#             if inside_board:
#                 mask = id_coords>=0
#                 id_coords, df_arr = id_coords[mask], df_arr[mask] # inside board
              
#             unique_cells = np.unique(id_coords)
#             fix_per_u_cell = np.zeros_like(unique_cells)  
#             for idx, cell in enumerate(unique_cells):
#                 fix_per_u_cell[idx] = np.unique(df_arr[id_coords == cell][:, -1]).size
                 
            
            
#             out_data[i, j] = fix_per_u_cell.mean()
            
#     return out_data


########################################
# For attantion maps
########################################

def get_num_samples(full_data):
    out_data = np.zeros([30, 15]) - 1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            out_data[i, j] =  df_arr[:, 0].size    
    return out_data


def get_bin_AM_from_fixations0(full_data,  xy_idx_pair=[-3, -2],):
    L = 8
    out_data = np.zeros([30, 15, L, L]) -1
    # board_map = np.zeros([L, L])
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            board_map = np.zeros([L, L])
            id_coords = df_arr[:, xy_idx_pair[0]] + L*df_arr[:, xy_idx_pair[1]]
            for ii in range(L):
                for jj in range(L):
                    id_coord = ii + L*jj
                    board_map[ii, jj] = df_arr[id_coords == id_coord].size > 0
                    # print(df_arr[id_coords == id_coord].size)
            out_data[i, j] = board_map
            
    return out_data


def get_bin_AM_from_fixations(full_data,  xy_idx_pair=[-3, -2],):
    L = 8
    out_data = np.zeros([30, 15, L, L]) -1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            
            
            
            board_map = np.zeros([L, L])
            id_coords = df_arr[:, xy_idx_pair[0]] + L*df_arr[:, xy_idx_pair[1]]
            id_coords_unique = np.unique(id_coords)
            id_coords_unique = id_coords_unique[id_coords_unique>=0]
            for id_coord in id_coords_unique:
                ii = id_coord % L
                jj = id_coord // L
                # board_map[ii, jj] = 1
                board_map[jj, ii] = 1
            out_data[i, j] = board_map
            
    return out_data

def get_bin_AM_from_fixations_v2(full_data,  xy_idx_pair=[-3, -2],):
    L = 8
    out_data = np.zeros([30, 15, L, L]) -1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            board_map = np.zeros([L, L])-1
            for ii in range(8):
                for jj in range(8):
                    cell_data = df_arr[(df_arr[:, xy_idx_pair[0]] == ii)*(df_arr[:, xy_idx_pair[1]] == jj)]
                    board_map[jj, ii] = 1*(cell_data.size > 0)
            out_data[i, j] = board_map
            
    return out_data

def get_count_AM_from_fixations(full_data,  xy_idx_pair=[-3, -2],):
    L = 8
    out_data = np.zeros([30, 15, L, L]) -1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            board_map = np.zeros([L, L])
            id_coords = df_arr[:, xy_idx_pair[0]] + L*df_arr[:, xy_idx_pair[1]]
            id_coords_unique = np.unique(id_coords)
            id_coords_unique = id_coords_unique[id_coords_unique>=0]
            for id_coord in id_coords_unique:
                ii = id_coord % L
                jj = id_coord // L
                coord_arr = df_arr[id_coords == id_coord]
                board_map[jj, ii] = np.unique(coord_arr[:, -1]).size
            out_data[i, j] = board_map
            
    return out_data


def get_accum_AM_from_fixations(full_data,  xy_idx_pair=[-3, -2],):
    L = 8
    out_data = np.zeros([30, 15, L, L]) -1
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            board_map = np.zeros([L, L])
            id_coords = df_arr[:, xy_idx_pair[0]] + L*df_arr[:, xy_idx_pair[1]]
            id_coords_unique = np.unique(id_coords)
            id_coords_unique = id_coords_unique[id_coords_unique>=0]
            for id_coord in id_coords_unique:
                ii = id_coord % L
                jj = id_coord // L
                coord_arr = df_arr[id_coords == id_coord]
                board_map[jj, ii] = coord_arr[:, -1].size
            out_data[i, j] = board_map
            
    return out_data









#################################
### For important cells
###########################


# auxiliary 
def discrete_coords_to_pixels(xy_pair, dx=102, dy=102, x0=521, y0=103):
    ul_point = np.asarray(xy_pair)*np.array([dx, dy]) + np.array([x0, y0])
    dr_point = ul_point + np.array([dx, dy])
    return ul_point, dr_point
    
 
def check_in_square(xy_arr, ref_ul_point, ref_dr_point, shift=0):
    xy_arr = np.asarray(xy_arr)
    n_samples, n_coords = xy_arr.shape
    mask = np.ones(n_samples)
    for i in range(n_coords):  # for x -> 0, y -> 1, and so on n_coords times
        mask_i = (xy_arr[:, i] >= ref_ul_point[i] - shift) * (xy_arr[:, i] < ref_dr_point[i] + shift)
        mask *= mask_i
    return mask.astype(bool)   

def check_in_square_per_xy_pair(xy_pair, ref_ul_point, ref_dr_point, shift=0):
    xy_pair = np.asarray(xy_pair)
    n_coords = xy_pair.shape[0]
    out = 0
    for i in range(n_coords):  # for x -> 0, y -> 1, and so on n_coords times
        if xy_pair[i] >= ref_ul_point[i] - shift and xy_pair[i] < ref_dr_point[i] + shift:
            out += 1
      
    out = out ==  n_coords
    return out 

def extract_coord_pairs(cell_str_list, imp_cells_str_mask):
    coord_pairs = []
    for cell_str in cell_str_list:
        b_map = imp_cells_str_mask == cell_str
        y_arr, x_arr = np.nonzero(b_map)

        if  x_arr.size != 0:
            assert y_arr.size == 1 and x_arr.size == 1, f"Error! More than one '{cell_str}'"\
                                                        f" for imp_cells_str_mask:\n{imp_cells_str_mask}  "                                
            coord_pairs += [ [x_arr[0],y_arr[0]] ]
    return coord_pairs


# feature functions

def get_imp_cell_fixation_count(full_data, imp_cells_str_list, imp_cells_str_arr, shift=0,  xy_idx_pair=[-3, -2]):
    L = len(imp_cells_str_list)
    out_data = np.zeros([30, 15, L])
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            coord_pairs = extract_coord_pairs(imp_cells_str_list, imp_cells_str_arr[j])
            for c_pair_id, c_pair in enumerate(coord_pairs):
                ul_point, dr_point = discrete_coords_to_pixels(c_pair)
                check_signal = check_in_square(df_arr[:, xy_idx_pair], ul_point, dr_point, shift=shift)
                out_data[i, j, c_pair_id] = np.unique(df_arr[check_signal][:, -1]).size
            
    return out_data


def get_imp_cell_fixation_durations(full_data, imp_cells_str_list, imp_cells_str_arr, shift=0,  xy_idx_pair=[-3, -2], imp_cells_count=4, step_type='post'):
    L = imp_cells_count
    out_data = np.zeros([30, 15, L])
    for i in tqdm(range(len(full_data))):
        for j in range(len(full_data[i])):
            df_arr = full_data[i][j]
            coord_pairs = extract_coord_pairs(imp_cells_str_list, imp_cells_str_arr[j])
            for c_pair_id, c_pair in enumerate(coord_pairs):
                    ul_point, dr_point = discrete_coords_to_pixels(c_pair)
                    check_signal =  check_in_square(df_arr[:, xy_idx_pair], ul_point, dr_point, shift=shift)
                    df_arr_selected = df_arr[check_signal]
                    if df_arr_selected.size != 0:
                        check_times = check_time_by_diff(df_arr_selected[:, 0], df_arr_selected[:, -1])
                        out_data[i, j, c_pair_id] = np.sum(check_times)
            
    return out_data 