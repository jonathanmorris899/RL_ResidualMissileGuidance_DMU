#pragma once
#include "State.h"
#include "Vehicle.h"
#include "Atmos.h"
#include "CONST.h"
#include <Eigen/Dense>  
class EOM_3DOF_ECFC_TARGET {
public:
    State EOM(double t, const State& x, double cmd_y, double cmd_z) {
        double rmag = x.pos.norm();
        double vmag = x.vel.norm();
        
        Eigen::Vector3d HDG;

        if (vmag>1e-6) {
        HDG = x.vel /vmag;
        } else {
        HDG = x.pos.normalized();
        }
        State dx;
        dx.pos = x.vel;
        dx.quat.coeffs().setZero();
        dx.omega.setZero();

        Eigen::Vector3d body_cmd(0.0, cmd_y, cmd_z);
                Eigen::Vector3d cmd_accel = x.quat*body_cmd;

        
        Eigen::Vector3d axial_cmd = HDG*cmd_accel.dot(HDG);
        cmd_accel = cmd_accel - axial_cmd;



        Eigen::Vector3d ctrl_force = x.mass * cmd_accel;
        // Eigen::Vector3d gravdir = -x.pos.normalized();
        // Eigen::Vector3d gravity = gravdir * x.mass * CONST::M_EARTH * CONST::Gu / (rmag * rmag);

        // Eigen::Vector3d omega_e(0, 0, CONST::OMEGA_EARTH); 
        // Eigen::Vector3d coriolis = -2.0 * x.mass * omega_e.cross(x.vel);
        // Eigen::Vector3d centripetal = -x.mass * omega_e.cross(omega_e.cross(x.pos));    

        Eigen::Vector3d ForceSum=ctrl_force ;

        dx.vel = ForceSum/x.mass;
        dx.mass = 0.0; //constant mass

        return dx;
    }
};