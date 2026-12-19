import os 
from tqdm import tqdm
import subprocess

COMMAND_OUTPUT_IN_STDERR = ["ssh", "bash"]

def format_prepath(prepath: str) -> str:
    """
    Check if the prepath exists, and if it is a folder. Then retunrns the prepath with / at the end whatever the input is.
    """
    assert os.path.exists(prepath), "given prepath does'nt exist : " + prepath
    assert os.path.isdir(prepath), "given prepath is not a folder : " + prepath
    return prepath if prepath[-1] == '/' else prepath + '/'

def flatten_paths_recursively(root_path:str, output_absolute_path:bool=False, depth: "int|None" = None, exclusion_list:'list[str]' = [], keep_dir=False, parent_folder=None):
    """
    return the list of the paths of all the file contained in root_path
    INPUT:
    - root_path
    - output_absolute_path : if set to True, will store the absolute path
    - depth : if not None will stop the elts search at the given step
    - exclusion_list : will ignore the files whose name repsect the regexp stored
    - keep_dir : keep dir within returned list
    """
    result = []
    if os.path.isfile(root_path) or(not(depth is None) and depth == 0 ):
        if output_absolute_path:
            return [os.path.abspath(root_path)]
        return [os.path.relpath(root_path, parent_folder)]
    
    root_path = format_prepath(root_path)
    if parent_folder is None:
        print("getting all paths")
        iterator = tqdm(os.listdir(root_path))
        parent_folder = root_path
    else:
        iterator = os.listdir(root_path)
    if keep_dir:
        result.append(root_path[:-1])
    for elt in iterator:
        elt_path = root_path + elt
        result += flatten_paths_recursively(elt_path, output_absolute_path, None if depth is None else depth - 1, exclusion_list=exclusion_list, keep_dir=keep_dir, parent_folder=parent_folder)
    return result


def run(cmd: str, launch_cmd_using_sys_env = True, do_not_split = True, use_shell=False)-> str:
    """
    Launch bash command and return the output
    INPUT: - cmd is the str of the command you want to launch, ex: "cd /home/test && ls -l"
           - launch_cmd_using_sys_env is a boolean. If set to True, the command will be launch with /etc/bashrc allowing to use the function defined in it
           - do_not_split=if set to True, the command will be launch in a subprocess as is. If False, the command will be split on space char
           - use shell, not recommended, do it if your command is a succession of bash commands
    """
    split_cmd = ''

    if launch_cmd_using_sys_env:
        split_cmd = "source /etc/bashrc && " + cmd
        split_cmd = ['bash', '-c'] +  [split_cmd]
    else:
        if do_not_split:
            split_cmd = [cmd]
        else:
            split_cmd = list(filter(lambda x: x != '', cmd.split(' ')))
    if launch_cmd_using_sys_env:
        ## bash -c doesn't work with subprocess.Popen
        cmd_return = subprocess.run(split_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=use_shell)
        std_out = cmd_return.stdout.decode('UTF-8')
        std_err = cmd_return.stderr.decode('UTF-8')
    else:
        # p = subprocess.Popen(split_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=use_shell)
        # std_out=''
        # std_err=''
        # while True:
        #     line_err=p.stderr.readline().decode('UTF-8')
        #     line_std = p.stdout.readline().decode('UTF-8')
        #     if not line_std and not line_std:
        #         break
        #     std_out+=line_std
        #     std_err+= line_err
        # some weird stuff happens with the above version
        cmd_return = subprocess.run(split_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=use_shell)
        std_out = cmd_return.stdout.decode('UTF-8')
        std_err = cmd_return.stderr.decode('UTF-8')
    if split_cmd[0] in COMMAND_OUTPUT_IN_STDERR:
        return std_err
    else:
        if (len(std_err) > 0):
            raise Exception(std_err)
        else:
            return std_out
        
def list_only_dirs(folder_path: str):
    folder_path = folder_path.replace(" ", "\ ")
    ls_types = run ("ls -l " + folder_path +" | awk '{print $1}'", False, True, True ).split("\n")[1:-1] # get rid of the header and the last empty \n
    ls_return = run ("ls " + folder_path, False, True, True ).split("\n")[:-1]
    dirs_list = [] 
    for elt_name, elt_type in zip(ls_return, ls_types):
        if elt_type[0] == "d":
            dirs_list.append(elt_name)
    return dirs_list

def get_relative_path(abs_path, data_path):
    """
    INPUT
    -----
    - abs_path: abs we want to extract the relative path from
    - data_path abs path that we consider to be the root path
    """
    data_path = os.path.normpath(data_path)
    splited_path = abs_path.split("/")
    for i in range(len(splited_path), 0, -1):
        if data_path in "/".join(splited_path[:-i]):
            return "/".join(splited_path[-i:])