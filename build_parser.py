from tree_sitter import Language
import os

def build_parser():
    build_dir = 'build'
    if not os.path.exists(build_dir):
        os.makedirs(build_dir)
    
   
    Language.build_library(
        os.path.join(build_dir, 'my-languages.so'),
        ['tree-sitter-cpp']
    )
    print("Tree-sitter parser built successfully at ./build/my-languages.so")

if __name__ == "__main__":
    build_parser()