#pragma once
#include <tcmodel/cmodel/fp32_add_pipeline.hpp>
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
/** @file shared_add_pool.hpp @brief 有限输入输出队列和独立启动间隔的共享加法池。 */
namespace tcmodel {
/** @brief 轮询分配共享加法器，各单元具有独立输入、输出队列和在途任务描述。 */
class SharedAddPool : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>                        clk{"clk"}, reset{"reset"};
  ReceivePort<MmaAddTask>                     tasks{"tasks"};
  sc_core::sc_vector<SendPort<ComputeResult>> results;
  explicit SharedAddPool(sc_core::sc_module_name name, MmaPipelineConfig config = {});
  ~SharedAddPool() override;
  [[nodiscard]] MmaStatistics statistics() const;
  void trace(sc_core::sc_trace_file* file,
             bool compute_internals = false) const;  ///< 队列与握手波形，可选运算内部级。

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
  void drive();
};
}
