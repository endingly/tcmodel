#pragma once
#include <deque>
#include <stdexcept>
#include <systemc>
#include <utility>
/** @file pipeline_channel.hpp @brief 上升沿采样、更新阶段提交的有限 ready/valid 事务通道。
 * @note 每个通道连接一个生产模块和一个消费模块；同拍可以传输多项，处理宽度由模块限定。
 * @note 接收端只见已提交的数据，发送端不能利用本拍刚释放的容量，不存在同拍穿透。
 */
namespace tcmodel {
/** @brief 生产端口；ready 等价于可预留容量，成功发送构成一次握手。 */
template <class T>
struct SendIf : virtual sc_core::sc_interface {
  virtual std::size_t free() const     = 0;
  virtual std::size_t capacity() const = 0;
  virtual bool send(const T&)          = 0;
  virtual void clear()                 = 0;
};
/** @brief 消费端口；peek 保持稳定，receive 成功构成一次握手。 */
template <class T>
struct ReceiveIf : virtual sc_core::sc_interface {
  virtual std::size_t available() const = 0;
  virtual const T& peek() const         = 0;
  virtual bool receive(T&)              = 0;
  virtual void clear()                  = 0;
};
template <class T>
using SendPort = sc_core::sc_port<SendIf<T>>;
template <class T>
using ReceivePort = sc_core::sc_port<ReceiveIf<T>>;
/** @brief 有限寄存事务 FIFO；两端 reset 分支均可调用 clear。 */
template <class T>
class PipelineChannel : public sc_core::sc_prim_channel, public SendIf<T>, public ReceiveIf<T> {
 public:
  PipelineChannel(const char* name, std::size_t depth = 2) : sc_prim_channel(name), depth_(depth) {
    if (!depth)
      throw std::invalid_argument("通道容量必须为正数");
  }
  std::size_t free() const override {
    return clearing_ ? 0 : depth_ - values_.size() - writes_.size();
  }
  std::size_t available() const override { return clearing_ ? 0 : values_.size() - reads_; }
  // Non-consuming inspection of committed requests. Pending writes from
  // this edge must not participate in arbitration or occupancy sampling.
  std::size_t committed() const { return clearing_ ? 0 : values_.size(); }
  const T& peek_at(std::size_t i) const {
    if (i >= available())
      throw std::out_of_range("channel lookahead");
    return values_[reads_ + i];
  }
  const T& peek() const override {
    if (!available())
      throw std::logic_error("读取空通道");
    return values_[reads_];
  }
  bool send(const T& value) override {
    if (!free())
      return false;
    writes_.push_back(value);
    request_update();
    return true;
  }
  bool receive(T& value) override {
    if (!available())
      return false;
    value = values_[reads_++];
    request_update();
    return true;
  }
  void clear() override {
    clearing_ = true;
    writes_.clear();
    reads_ = 0;
    request_update();
  }
  std::size_t capacity() const override { return depth_; }  ///< 固定容量。
 private:
  std::size_t   depth_, reads_{};
  bool          clearing_{};
  std::deque<T> values_, writes_;
  void update() override {
    if (clearing_)
      values_.clear();
    else {
      while (reads_ != 0) {
        values_.pop_front();
        --reads_;
      }
      for (auto& v : writes_)
        values_.push_back(std::move(v));
    }
    writes_.clear();
    reads_    = 0;
    clearing_ = false;
  }
};
}
