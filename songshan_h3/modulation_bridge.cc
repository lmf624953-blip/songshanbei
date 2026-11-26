// Host registration and tensor views only. All arithmetic is NineToothed.
#include <pybind11/pybind11.h>
#include <torch/csrc/autograd/python_variable.h>
#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/ops/h3_modulation.hpp"

namespace py = pybind11;
using infinicore::Tensor;
using infinicore::graph::GraphTensor;
namespace {
struct RmsPlan { GraphTensor out, input, weight, table, indices; float epsilon; int component; };
struct GatePlan { GraphTensor out, input, update, table, indices; int component; };
py::object view(const Tensor &tensor) {
    return py::reinterpret_steal<py::object>(THPVariable_Wrap(infinicore::adaptor::to_aten_tensor(tensor)));
}
void check_graph() {
    if (infinicore::context::isGraphRecording())
        throw std::runtime_error("NineToothed modulation callbacks require device graph capture disabled");
}
void *rms_plan(Tensor out, const Tensor &input, const Tensor &weight,
               const Tensor &table, const Tensor &indices, float epsilon, int component) {
    check_graph();
    return new RmsPlan{GraphTensor(out),GraphTensor(input),GraphTensor(weight),
                       GraphTensor(table),GraphTensor(indices),epsilon,component};
}
void rms_run(void *meta) {
    auto *p=static_cast<RmsPlan *>(meta);
    py::gil_scoped_acquire gil;
    try {
        py::module_::import("songshan_h3.modulation_bridge").attr("rms")(
            view(p->out),view(p->input),view(p->weight),view(p->table),view(p->indices),
            p->epsilon,p->component,reinterpret_cast<uintptr_t>(infinicore::context::getStream()));
    } catch (py::error_already_set &error) { throw std::runtime_error(error.what()); }
}
void gate_run(void *meta) {
    auto *p=static_cast<GatePlan *>(meta);
    py::gil_scoped_acquire gil;
    try {
        py::module_::import("songshan_h3.modulation_bridge").attr("gate")(
            view(p->out),view(p->input),view(p->update),view(p->table),view(p->indices),
            p->component,reinterpret_cast<uintptr_t>(infinicore::context::getStream()));
    } catch (py::error_already_set &error) { throw std::runtime_error(error.what()); }
}
void *gate_plan(Tensor out, const Tensor &input, const Tensor &update,
                const Tensor &table, const Tensor &indices, int component) {
    check_graph();
    return new GatePlan{GraphTensor(out),GraphTensor(input),GraphTensor(update),
                        GraphTensor(table),GraphTensor(indices),component};
}
void rms_cleanup(void **meta) { delete static_cast<RmsPlan *>(*meta); *meta=nullptr; }
void gate_cleanup(void **meta) { delete static_cast<GatePlan *>(*meta); *meta=nullptr; }
} // namespace
PYBIND11_MODULE(_modulation_bridge,m) {
    m.def("register_hygon",[] {
        using namespace infinicore::op;
        const auto device=infinicore::Device::Type::HYGON;
        H3RmsAdaLN::plan_dispatcher().registerDevice(device,&rms_plan);
        H3RmsAdaLN::run_dispatcher().registerDevice(device,&rms_run);
        H3RmsAdaLN::cleanup_dispatcher().registerDevice(device,&rms_cleanup);
        H3GatedResidual::plan_dispatcher().registerDevice(device,&gate_plan);
        H3GatedResidual::run_dispatcher().registerDevice(device,&gate_run);
        H3GatedResidual::cleanup_dispatcher().registerDevice(device,&gate_cleanup);
    });
    m.def("rms",&infinicore::op::H3RmsAdaLN::execute);
    m.def("gate",&infinicore::op::H3GatedResidual::execute);
}
