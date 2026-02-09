import numpy as np 
import pandas as pd
import scipy as sc 
import matplotlib.pyplot as plt
import sys
import os
import copy



# low level functions
# function to work with pixel data
def get_chess_coord(point_px, dx=102, dy=102, x0=521, y0=103, nx=8, ny=8):
    x, y = point_px[0] - x0, point_px[1] - y0
    # grid_points_x = np.arange(0, 102*nx, 102, dtype=int)
    # grid_points_y = np.arange(0, 102*ny, 102, dtype=int)
    grid_points = np.arange(0, 102*nx, 102, dtype=int)
    x = np.sum(x-grid_points >= 0)-1  if x >= 0 and x < nx*dx  else -1
    y = np.sum(y-grid_points >= 0)-1  if y >= 0 and y < ny*dy  else -1
    
    if x == -1 or y == -1:
        x, y = -1, -1
    return [x, y]




# function for high level data process 

# get df of the record for a participant (subject)
def get_df_sub_rec(sub_num, save_dir='', verbose=0):
    sub_name, rec_name =  sub_num, f"{sub_num:02d}_1"
    file_path = os.path.join(save_dir, f"chess2.0__{rec_name}__{sub_name}.tsv")
    if verbose > 0:
        print(rec_name, sub_name, file_path)
    df_sub = pd.read_csv(file_path, sep='\t', index_col='index')
    df_sub.index.name = None

    assert df_sub['Event'].iloc[0] == 'RecordingStart' and df_sub['Event'].iloc[-1] == 'RecordingEnd', 'Error with RecordingStart and RecordingEnd'
    
    # skip calibration 
    df_sub_rec = df_sub.copy().loc[(df_sub[df_sub['Event'] == 'Eye tracker Calibration end']).index.item()+1:]
    df_sub_rec = df_sub_rec[df_sub_rec['Sensor'] != 'Mouse']
    # df_sub_rec = df_sub_rec[df_sub_rec['Sensor'] != 'Mouse']
    
    return df_sub_rec





# check puzzles of one mouse down and up + 'WebStimulusEnd'
def check_puzzles(df_puzzle_dict, df_table=None):
    for puzzle_key in df_puzzle_dict.keys():
        # print(puzzle_key)
        df = df_puzzle_dict[puzzle_key]
        # print(df.columns)
        # normal situations
        flag_normal = False
        if (df['Event'] == 'MouseEvent').sum() == 2:
            flag1 = df[['Event', 'Event value']][df['Event'] == 'MouseEvent'].iloc[0, 1] == 'Down, Left'
            flag2 = df[['Event', 'Event value']][df['Event'] == 'MouseEvent'].iloc[1, 1] == 'Up, Left'
            flag3 = (df['Event'] == 'WebStimulusEnd').sum() == 1
            if flag1 and flag2 and flag3:
                flag_normal = True
             
               
        if not flag_normal:
            # print(f"{puzzle_key} is not normal:")
            # print(df[['Event', 'Event value' ]].dropna())
            # print()
            pass
        else:
            # print(f"{puzzle_key} is normal:")
            # print(df[['Event', 'Event value' ]].dropna())
            # print()
            pass
        if df_table is not None:
            df_table.iloc[-1, int(puzzle_key.split('_')[-1])-1] = flag_normal
            

# decode cell of ends_table           
def decode_ends_code(end_code):
    event_code = end_code.split('_')[0]
    event_value_code = end_code.split('_')[1].split('[')[0]
    event_id_code = end_code.split('[')[1].strip(']')
    
    # Event
    if event_code in ['m']:
        event = 'MouseEvent'
    else:
        assert False, f"event_code={event_code} is not realized"
    
    # Event value  
    if event_value_code in ['u', 'up']:
        event_value = 'Up, Left'
    elif event_value_code in ['d', 'down']:
        event_value = 'Down, Left'
    else:
        assert False, f"event_value_code={event_value_code} is not realized"
    
    # Event id      
    event_id = int(event_id_code)
    
    return event, event_value, event_id  


# trim puzzle based on sub_num and ends_table
def trim_puzzle_dict(df_puzzle_dict, sub_num, ends_table, trim=True, verbose=1, do_copy=False):
    if do_copy:
        df_puzzle_dict = copy.deepcopy(df_puzzle_dict)
        
    for puzzle_key in df_puzzle_dict.keys():
        if verbose > 0:
            print(puzzle_key , f'and sub {sub_num}:', end='\t')
        df = df_puzzle_dict[puzzle_key]
        event, event_value, event_id = decode_ends_code(ends_table.loc[sub_num, puzzle_key])
        if verbose > 0:
            print(event, event_value, event_id, end='\t->\t')
        event_df = df[['Event', 'Event value', 'Recording timestamp [ms]']][(df['Event'] == event) * (df['Event value'] == event_value)]
        if verbose > 1:
            print()
            print(event_df)
        event_index = event_df.index[event_id]
        # event_line = pd.DataFrame(event_df.iloc[event_id, :])
        if verbose > 0:
            print(f"index = {event_index}, rows number: {df.shape[0]} -> ", end='')
            # print()
        # print(event_line)
        if trim:
            df_puzzle_dict[puzzle_key] = df.loc[:event_index, :] # event_index will be included!
            
        if verbose > 0:
            print(f"{df_puzzle_dict[puzzle_key].shape[0]}")
            
    return df_puzzle_dict
            
            
            






# extract_puzzles from df_sub_rec
def extract_puzzles(df_sub_rec, event_start='URLStart', event_end='URLEnd', spacial_order=None, puzzle_N=15):
    # extract puzzles 
    
    puzzle_starts = df_sub_rec[df_sub_rec['Event'] == event_start]
    puzzle_ends = df_sub_rec[df_sub_rec['Event'] == event_end]
    # print(puzzle_starts.shape)
    assert puzzle_starts.shape == puzzle_ends.shape, 'Error, starts and end shapes should be the same'
    
    
    if spacial_order is None:
        spacial_order = list(range(1, puzzle_starts.shape[0]+1))


    # df_puzzle_list = []
    df_puzzle_dict = {}
    # for i in range(puzzle_starts.shape[0])[-puzzle_N:]:
    for i in range(puzzle_starts.shape[0]):
        if spacial_order[i] <= 0:
            continue
            
        df_puzzle_i = df_sub_rec.loc[puzzle_starts.index[i]:puzzle_ends.index[i]]
        df_puzzle_i = df_puzzle_i.iloc[1:-1, :]
        
        
        key = f"puzzle_{spacial_order[i]}"
        df_puzzle_dict[key] = df_puzzle_i
        # df_puzzle_list += [df_puzzle_i[df_puzzle_i['Sensor']=='Eye Tracker']]
        
    # sort dict keys
    keys_to_sort = [key.split('_')[0] + '_' + f"{int(key.split('_')[1]):02d}" for key in list(df_puzzle_dict.keys())]
    keys_to_sort.sort()
    keys = [key.split('_')[0] + '_' + str(int(key.split('_')[1])) for key in keys_to_sort]
    df_puzzle_dict = {key: df_puzzle_dict[key] for key in keys}
    return df_puzzle_dict
    
  
# extract df with  discrete_coordinates of Gaze points 
def get_df_discrete_coord(df_puzzle, get_chess_coord_fun, drop_outboard=False, df_preproc=True): 
    df_puzzle = df_puzzle[df_puzzle['Sensor'] == "Eye Tracker"]  
    df_discrete_coord = df_puzzle[['Gaze point X [DACS px]', 'Gaze point Y [DACS px]']].apply(get_chess_coord_fun, raw=True, axis=1)
    df_discrete_coord['timestamp'] = (df_puzzle['Recording timestamp [ms]'] - df_puzzle['Recording timestamp [ms]'].iloc[0])
    if drop_outboard:
        df_discrete_coord = df_discrete_coord[ (df_discrete_coord.iloc[:, 0] != -1)*(df_discrete_coord.iloc[:, 1] != -1) ]
    return df_discrete_coord

def get_df_discrete_coord_old(df_puzzle, get_chess_coord_fun, drop_outboard=False): 
    # df_puzzle = df_puzzle[df_puzzle['Sensor'] == "Eye Tracker"]  
    df_discrete_coord = df_puzzle[['Gaze point X [DACS px]', 'Gaze point Y [DACS px]']].apply(get_chess_coord_fun, raw=True, axis=1)
    df_discrete_coord['timestamp'] = (df_puzzle['Recording timestamp [ms]'] - df_puzzle['Recording timestamp [ms]'].iloc[0])
    if drop_outboard:
        df_discrete_coord = df_discrete_coord[ (df_discrete_coord.iloc[:, 0] != -1)*(df_discrete_coord.iloc[:, 1] != -1) ]
    return df_discrete_coord




# combination of extract_puzzles and get_df_discrete_coord
def process_coord(df_puzzle, get_chess_coord_fun, th=120, sub_map_size=8,timestamp_col_id=-1 ):  
    arr_coord = df_puzzle[['Gaze point X [DACS px]', 'Gaze point Y [DACS px]', 'Recording timestamp [ms]']].to_numpy()
    arr_coord[:, -1] = arr_coord[:, -1]  - arr_coord[0, -1]

    sub_map, dt = np.zeros([sub_map_size, sub_map_size], dtype=int), 0
    counter_t, x_buf, y_buf = 0,  -1, -1
    for i in range(0,arr_coord.shape[0]):
        x, y = get_chess_coord_fun([arr_coord[i,0], arr_coord[i,1]])
        if x == -1 or y == -1:
            continue
        
        if i > 0:
            dt =  arr_coord[i, timestamp_col_id] - arr_coord[i-1, timestamp_col_id]
            
        if  x != x_buf or y != y_buf:
            if counter_t > th:

                sub_map[y_buf][x_buf] = 1
                          
        counter_t = counter_t + dt if (x == x_buf and y == y_buf) else dt      
        x_buf, y_buf  = x, y
              
    return sub_map






### truth map functions 

#binary truth map
def get_binary_truth_map_old(df_discret_coord, th=120, sub_map_size=8,timestamp_col_id=-1):
    # slower version
    sub_map, dt = np.zeros([sub_map_size, sub_map_size], dtype=int), 0
    counter_t, x_buf, y_buf = 0,  -1, -1
    for i in range(0,df_discret_coord.shape[0]):
        # x, y = int(df_discret_coord[i,0]), int(df_discret_coord[i,1])
        x, y = df_discret_coord[i,0], df_discret_coord[i,1]
        if x == -1 or y == -1:
            continue
        
        if i > 0:
            # dt =  int(df_discret_coord[i, timestamp_col_id]) - int(df_discret_coord[i-1, timestamp_col_id])
            dt =  df_discret_coord[i, timestamp_col_id] - df_discret_coord[i-1, timestamp_col_id]
            
        if  x != x_buf or y != y_buf:
            if counter_t > th:

                sub_map[y_buf][x_buf] = 1
                          
        counter_t = counter_t + dt if (x == x_buf and y == y_buf) else dt      
        x_buf, y_buf  = x, y
              
    return sub_map

def get_binary_truth_map(arr_xyt, th=120, sub_map_size=8, timestamp_col_id=-1, verbose=0):
    # faster version
    sub_map = np.zeros([sub_map_size, sub_map_size], dtype=int)
    arr_dt = np.concatenate([np.array([0]), np.diff(arr_xyt[:, timestamp_col_id], 1, )])
    counter_t, x_buf, y_buf = 0,  -1, -1
    for i in range(0,arr_xyt.shape[0]):
        # x, y = int(df_discret_coord[i,0]), int(df_discret_coord[i,1])
        x, y = arr_xyt[i,0], arr_xyt[i,1]
        if x == -1 or y == -1:
            continue
        
        if  x != x_buf or y != y_buf:
            if counter_t > th:

                sub_map[y_buf][x_buf] = 1
                          
        counter_t = counter_t + arr_dt[i] if (x == x_buf and y == y_buf) else arr_dt[i]       
        x_buf, y_buf  = x, y
              
    return sub_map



# ## test realizations
# get_abs_gaze_time:    483 μs ± 19.7 μs - for 2 loop of 8x8,  np.functions, dt as np.array
# get_abs_gaze_time2:   1.2 ms ± 38.6 μs - for direct method (loop through samples), dt is calculated online 
# get_abs_gaze_time3:   952 μs ± 19.2 μs - for direct method (loop through samples), dt as np.array


def get_abs_gaze_time(arr_xyt, t_last=None, sub_map_size=8, time_idx=-1, verbose=0, first_get_dt=True):
    
    
    if first_get_dt:
        # initialize sub_map with all zeros and calculate delta times between samples. First delta time = 0.
        sub_map = np.zeros([sub_map_size, sub_map_size], dtype=int)
        arr_dt = np.concatenate([np.array([0]), np.diff(arr_xyt[:, time_idx], 1, )])
        # cut off the t_last time from the end
        if t_last is not None and  t_last != -1:
            ts_idx = get_last_samples_idx(arr_xyt, t_last, t_id=time_idx, verbose=verbose)
            arr_xyt, arr_dt = arr_xyt[ts_idx:], arr_dt[ts_idx:]
    else:
        # cut off the t_last time from the end
        if t_last is not None and  t_last != -1:
            arr_xyt = get_last_samples(arr_xyt, t_last, t_id=time_idx, verbose=verbose)
        # initialize sub_map with all zeros and calculate delta times between samples. First delta time = 0.   
        sub_map = np.zeros([sub_map_size, sub_map_size], dtype=int)
        arr_dt = np.concatenate([np.array([0]), np.diff(arr_xyt[:, time_idx], 1, )])

    # go for each cell of the chess board 
    for i in range(sub_map_size):
        for j in range(sub_map_size):
            # form mask (1d array, along sample dimension), which has True for all samples with coordinates = [i, j]
            # here I select samples for coordinates [i, j] of the vector of delta times and sum up them 
            mask = (arr_xyt[:, 0] == i) *  (arr_xyt[:, 1] == j)
            sub_map[j, i] = arr_dt[mask].sum()

    return sub_map


def get_abs_gaze_time_fortest(arr_xyt, t_last=None, sub_map_size=8, time_idx=-1, verbose=0):
    
    
    sub_map = np.zeros([sub_map_size, sub_map_size], dtype=int)
    arr_dt = np.concatenate([np.array([0]), np.diff(arr_xyt[:, time_idx], 1, )])
    # cut off the t_last time from the end
    if t_last is not None and  t_last != -1:
        ts_idx = get_last_samples_idx(arr_xyt, t_last, t_id=time_idx, verbose=verbose)
        arr_xyt = arr_xyt[ts_idx:] 
        arr_dt = arr_dt[ts_idx:] 
        # arr_xyt, id= get_last_samples(arr_xyt, t_last, t_id=time_idx, verbose=verbose)
        # arr_xyt = arr_xyt
        
    # sub_map = np.zeros([sub_map_size, sub_map_size], dtype=int)
    # arr_dt = np.concatenate([np.array([0]), np.diff(arr_xyt[:, time_idx], 1, )])

    for i in range(sub_map_size):
        for j in range(sub_map_size):
            mask = (arr_xyt[:, 0] == i) *  (arr_xyt[:, 1] == j)
            sub_map[j, i] = arr_dt[mask].sum()
            if j== 5 and i == 4:
                out = arr_dt[mask]
                out_mask = mask
                # print(sub_map[j, i])

    return sub_map #, out, out_mask, arr_dt, arr_xyt

def get_last_samples_idx(array_2d, t_last_ms, t_id=-1, verbose=0):
    last_time = array_2d[-1, t_id]
    ts_nominal = (last_time - t_last_ms)
    arr_dt = np.abs(array_2d[:, t_id] - ts_nominal)
    ts_idx = np.argmin(arr_dt) 
    ts, dt_s= array_2d[ts_idx, t_id], arr_dt[ts_idx]
    if verbose>0:
        print(f"For last_time={last_time/1000}s and t_last={t_last_ms/1000}s, delta of start"+\
              f" time={ts/1000}s with the closed sample time is {dt_s/1000}s")
    return ts_idx

def get_first_samples_idx(array_2d, t_first_ms, t_id=-1, verbose=0):
    first_time = array_2d[0, t_id]
    ts_nominal = (first_time + t_first_ms)
    
    arr_dt = np.abs(array_2d[:, t_id] - ts_nominal)
    ts_idx = np.argmin(arr_dt) 
    ts, dt_s= array_2d[ts_idx, t_id], arr_dt[ts_idx]
    if verbose>0:
        print(f"For first_time={first_time/1000}s and t_first={t_first_ms/1000}s, delta of start"+\
              f" time={ts/1000}s with the closed sample time is {dt_s/1000}s")
    return ts_idx


def get_last_samples(array_2d, t_last_ms, t_id=-1, verbose=0):
    last_time = array_2d[-1, t_id]
    ts_nominal = (last_time - t_last_ms)
    arr_dt = np.abs(array_2d[:, t_id] - ts_nominal)
    ts_idx = np.argmin(arr_dt) 
    ts, dt_s= array_2d[ts_idx, -1], arr_dt[ts_idx]
    if verbose>0:
        print(f"For last_time={last_time/1000}s and t_last={t_last_ms/1000}s, delta of start"+\
              f" time={ts/1000}s with the closed sample time is {dt_s/1000}s")
    return array_2d[ts_idx:, :]  #, ts_idx


def get_last_samples_old(array_2d, t_last_ms, t_id=-1, verbose=0):
    full_time = array_2d[-1, t_id] - array_2d[0, t_id]
    ts_nominal = (full_time - t_last_ms)
    arr_dt = np.abs(array_2d[:, t_id] - ts_nominal)
    ts_idx = np.argmin(arr_dt)
    ts, dt_s= array_2d[ts_idx, -1], arr_dt[ts_idx]
    if verbose>0:
        print(f"For full_time={full_time/1000}s and t_last={t_last_ms/1000}s, delta of start"+\
              f" time={ts/1000}s with the closed sample time is {dt_s/1000}s")
    return array_2d[ts_idx:, :]
    

def get_abs_gaze_time2(arr_xyt, t_last=None, sub_map_size=8, time_idx=-1, verbose=0):
    # cut off the t_last time from the end
    if t_last is not None and  t_last != -1:
        arr_xyt = get_last_samples(arr_xyt, t_last, t_id=time_idx, verbose=verbose)
    
    sub_map, dt = np.zeros([sub_map_size, sub_map_size], dtype=int), 0
    
    for i in range(0, arr_xyt.shape[0]):
        x, y = arr_xyt[i,0], arr_xyt[i,1]
        if x == -1 or y == -1:
            continue
        
        if i > 0:
            dt =  arr_xyt[i, time_idx] - arr_xyt[i-1, time_idx]
            
        sub_map[y][x] += dt
              
    return sub_map


def get_abs_gaze_time3(arr_xyt, t_last=None, sub_map_size=8, time_idx=-1, verbose=0):
    # cut off the t_last time from the end
    if t_last is not None and  t_last != -1:
        arr_xyt = get_last_samples(arr_xyt, t_last, t_id=time_idx, verbose=verbose)
        
    sub_map = np.zeros([sub_map_size, sub_map_size], dtype=int)
    arr_dt = np.concatenate([np.array([0]), np.diff(arr_xyt[:, time_idx], 1, )])
    
    for i in range(0,arr_xyt.shape[0]):
        x, y = arr_xyt[i,0], arr_xyt[i,1]
        if x == -1 or y == -1:
            continue
                    
        sub_map[y][x] += arr_dt[i]
              
    return sub_map


### important puzzle cell