"""Private-only convenience entry; all execution is owned by eval_all_queue."""
import sys
from recipe.eval_all_queue import main

if __name__ == '__main__':
    main([*sys.argv[1:], '--settings', 'private', '--methods',
          'LatentMAS', 'KITE', 'CacheBack', 'KVComm', '--auto-gpus'])
