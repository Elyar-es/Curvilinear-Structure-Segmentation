import os
import zipfile

def copy_py_files_to_zip(base_dir, zip_path, list_skip):
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(base_dir):
            dirs[:] = [d for d in dirs if d not in list_skip]
            
            for file in files:
                if file.endswith(".py"):
                    source_path = os.path.join(root, file)
                    relative_path = os.path.relpath(source_path, base_dir)
                    zipf.write(source_path, relative_path)
                    print(f"Added to zip: {source_path}")

base_directory = "."  
zip_file_path = "../Road_2D_EEF.zip"
list_skip = ["logs", "configs"]

copy_py_files_to_zip(base_directory, zip_file_path, list_skip)
