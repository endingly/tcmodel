"""验证固定存储资源下的持续请求、回环前进性和令牌守恒。"""
import sys
from test_mma_study import invoke

def main(executable):
    """满上下文长流与显式单令牌预算均须正确排空。"""
    invoke(executable, '--sweep-hardware', '--m', 16, '--n', 8, '--k', 64,
           '--requests', 64, '--max-cycles', 120000)
    invoke(executable, '--sweep-hardware', '--m', 16, '--n', 8, '--k', 64,
           '--requests', 16, '--max-cycles', 120000, '--adders', 8, '--reduction-credits', 0)
    rows = invoke(executable, '--sweep-hardware', '--m', 3, '--n', 5, '--k', 17,
                  '--requests', 4, '--reduction-credits', 1, '--max-cycles', 30000)
    assert all(int(row['peak_reduction_credits']) == 1 for row in rows)
    invoke(executable, '--dp', 4, '--m', 1, '--n', 1, '--k', 64, '--requests', 16,
           '--contexts', 16, '--operand-buffers', 1, '--local-reduction-slots', 5,
           '--max-cycles', 60000)
    print('持续流、受限归约和单令牌配置数值正确且排空后令牌为零')

if __name__ == '__main__': main(sys.argv[1])
