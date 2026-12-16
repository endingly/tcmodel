#include <ostream>
#include <tcmodel/cmodel/mma_types.hpp>
namespace tcmodel {
bool MmaRequest::operator==(const MmaRequest& other) const {
  return shape.m == other.shape.m && shape.n == other.shape.n && shape.k == other.shape.k &&
         a == other.a && b == other.b && c == other.c && tag == other.tag && mode == other.mode &&
         a_source == other.a_source && chain_id == other.chain_id && step == other.step &&
         steps == other.steps;
}
bool MmaResponse::operator==(const MmaResponse& other) const {
  return shape.m == other.shape.m && shape.n == other.shape.n && shape.k == other.shape.k &&
         d == other.d && tag == other.tag;
}
std::ostream& operator<<(std::ostream& out, const MmaRequest& value) {
  return out << "MMA tag=" << value.tag;
}
std::ostream& operator<<(std::ostream& out, const MmaResponse& value) {
  return out << "MMA result tag=" << value.tag;
}
void sc_trace(sc_core::sc_trace_file* file, const MmaRequest& value, const std::string& name) {
  sc_core::sc_trace(file, value.tag, name + ".tag");
  sc_core::sc_trace(file, value.shape.m, name + ".m");
  sc_core::sc_trace(file, value.shape.n, name + ".n");
  sc_core::sc_trace(file, value.shape.k, name + ".k");
}
void sc_trace(sc_core::sc_trace_file* file, const MmaResponse& value, const std::string& name) {
  sc_core::sc_trace(file, value.tag, name + ".tag");
  sc_core::sc_trace(file, value.shape.m, name + ".m");
  sc_core::sc_trace(file, value.shape.n, name + ".n");
  sc_core::sc_trace(file, value.shape.k, name + ".k");
}

}
