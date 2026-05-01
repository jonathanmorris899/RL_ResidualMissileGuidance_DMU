#include <pybind11/pybind11.h>
#include <pybind11/stl.h>   
#include <pybind11/eigen.h> 
#include "SimEnv.h"       
//this converts C++ into something that can be called in python. 
namespace py = pybind11;

PYBIND11_MODULE(py6dof, m) {
    m.doc() = "Minimalist 3DOF Missile Simulation Environment";

    py::class_<State>(m, "State")
        .def_readwrite("pos", &State::pos)
        .def_readwrite("vel", &State::vel);

    py::class_<Missile>(m, "Missile")
        .def_readwrite("state", &Missile::state);

    py::class_<Target>(m, "Target")
        .def_readwrite("state", &Target::state);

    py::class_<StepResult>(m, "StepResult")
        .def(py::init<>())
        .def_readwrite("observation", &StepResult::observation)
        .def_readwrite("reward", &StepResult::reward)
        .def_readwrite("terminal", &StepResult::terminal);

    py::class_<SimEnv>(m, "SimEnv")
        .def(py::init<>())
        
        .def("step", &SimEnv::step, py::arg("nn_cmd_accel"))
        
        .def("reset", &SimEnv::reset, 
             py::arg("missile_alt"), 
             py::arg("missile_az_deg"), 
             py::arg("missile_elev_deg"), 
             py::arg("missile_vel_ms"), 
             py::arg("target_alt_m"), 
             py::arg("target_theta_deg"), 
             py::arg("target_az_deg"),    
             py::arg("target_range_m"),
             py::arg("target_vel_ms"),    
             py::arg("target_manu_type"),
             py::arg("target_manu_period"),
             py::arg("target_manu_cycles"),
             py::arg("target_manu_amp"),
             py::arg("target_manu_init"),
             py::arg("debug") = false)

             
        .def_readwrite("t", &SimEnv::t)
        .def_readwrite("CPA", &SimEnv::CPA)
        
        .def_property_readonly("missile", [](SimEnv& env) -> Missile& { return env.missileObj; }, py::return_value_policy::reference_internal)
        .def_property_readonly("target", [](SimEnv& env) -> Target& { return env.targetObj; }, py::return_value_policy::reference_internal);
}