# CPU profile

Offline legacy and basis sweep, including review export and reload.

```text
         4135186 function calls (4122212 primitive calls) in 25.669 seconds

   Ordered by: cumulative time
   List reduced from 1203 to 20 due to restriction <20>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       13    0.450    0.035   19.134    1.472 verify_deformation.py:25(browline_case)
       13    0.008    0.001   16.140    1.242 engine.py:47(deform)
        5    0.261    0.052    9.152    1.830 rim_deformer.py:70(apply)
       10    4.976    0.498    8.643    0.864 rim_deformer.py:315(_propagate_to_frame)
       10    1.483    0.148    4.731    0.473 basis_deformer.py:72(deform)
        4    0.001    0.000    4.519    1.130 smoother.py:50(apply)
       20    0.061    0.003    4.355    0.218 smoother.py:92(_smooth_mesh)
      480    1.264    0.003    3.726    0.008 smoother.py:139(_compute_laplacian_vectorised)
4109/2035    0.032    0.000    2.990    0.001 caching.py:115(get_cached)
     9123    0.084    0.000    2.164    0.000 caching.py:673(__hash__)
18638/18539    0.039    0.000    2.001    0.000 {built-in method builtins.hash}
    10603    0.043    0.000    1.991    0.000 caching.py:358(verify)
       41    0.023    0.001    1.989    0.049 scene.py:7(prepare_scene)
    14853    0.038    0.000    1.958    0.000 caching.py:201(__hash__)
    12958    1.886    0.000    1.915    0.000 caching.py:44(hash_fallback)
    54196    1.796    0.000    1.886    0.000 {method 'reduce' of 'numpy.ufunc' objects}
       12    0.001    0.000    1.625    0.135 engine.py:102(_refresh_normals)
      136    0.001    0.000    1.606    0.012 base.py:1974(fix_normals)
      565    0.014    0.000    1.559    0.003 base.py:3283(copy)
    13526    0.648    0.000    1.459    0.000 _linalg.py:2615(norm)



```

The same process recorded 445.6 MiB peak working set. The earlier sweep spent 7.66 s in 24 brute-force symmetry nearest-neighbour calls. The final sweep uses SciPy cKDTree. Concurrent desktop activity and profiler overhead limit wall-clock comparisons.
