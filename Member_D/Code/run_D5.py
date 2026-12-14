import os
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
if __name__=='__main__':
    from src.D5_model_training import run
    run()
    from src.D5_model_comparison import compare
    compare()
