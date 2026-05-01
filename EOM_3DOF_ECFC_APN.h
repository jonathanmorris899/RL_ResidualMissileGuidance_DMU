#pragma once
#include "State.h"
#include "Vehicle.h"
#include "Atmos.h"
#include "CONST.h"
#include <Eigen/Dense>  

class EOM_3DOF_ECFC_GUIDED{
    public:
        double APN_gain;
        bool blind_mode = false;
        Eigen::Vector3d saved_accel=Eigen::Vector3d::Zero();
        State EOM(double t, const State& x, Vehicle& vehicle, const State& target, Eigen::Vector3d target_accel,double bias_y,double bias_z) {
            double rmag = x.pos.norm();
            double vmag = x.vel.norm();
            Eigen::Vector3d HDG;
            if (vmag > 1e-6) {
                HDG = x.vel / vmag;
            } else {
                HDG = x.pos.normalized();
            }

            Atmos AtmoModel;
            AtmosState env = AtmoModel.getProps(rmag - CONST::R_EARTH);
            double q = (vmag > 1e-6) ? env.rho * 0.5 * std::pow(vmag, 2) : 0.0;

            State dx;
            dx.pos = x.vel;
            dx.quat.coeffs().setZero();
            dx.omega.setZero();

            //GUIDANCE
            Eigen::Vector3d cmd_accel = Eigen::Vector3d::Zero();

            //APN GUIDANCE: this if statements computes the APN +bias command and gives cmd_accel
            if (APN_gain >0) {
                
                Eigen::Vector3d y= x.pos-target.pos;
                Eigen::Vector3d ydot=x.vel-target.vel;

                double range= y.norm();
                //just prevents divide by zero errors, the blind mode thing should fix this but just incase
                if (range > 1e-6){
                    Eigen::Vector3d gamma = y / range; //line of sight
                    double Vc=-ydot.dot(gamma);
                    double t_go = range/std::max(Vc,.01);//added the max just so if we're going the wrong way it doesnt freak.
                    if (t_go<.25){
                        blind_mode=true;
                    }
                    if (blind_mode){
                        cmd_accel=saved_accel;
                    }
                    else{
                        Eigen::Vector3d gvec=-x.pos.normalized()*(CONST::Gu * CONST::M_EARTH / (rmag * rmag));
                        //i think technically i should add in coriolis to target_accel +gvec but that seems so minor imma leave it out.
                        Eigen::Vector3d ZEM = y + ydot * t_go + (0.5 * (target_accel+gvec) * std::pow(t_go, 2)); 
                        Eigen::Vector3d nc = -APN_gain *ZEM/(std::pow(t_go,2)+1e-6);
                        Eigen::Vector3d total_accel= nc;
                        Eigen::Vector3d nn_bias(0,bias_y,bias_z);
                        cmd_accel=total_accel+x.quat*nn_bias;
                        Eigen::Vector3d axial_cmd=HDG*cmd_accel.dot(HDG);
                        cmd_accel=cmd_accel-axial_cmd;
                        double cmd_mag= cmd_accel.norm();
                        if (cmd_mag > vehicle.g_limit *CONST::G){
                            cmd_accel= cmd_accel.normalized()*(vehicle.g_limit*CONST::G);
                        }

                    }
                    saved_accel=cmd_accel;

                }

            }
            double CL = 0.0;
            double CDi = 0.0;
            double CL_calc=0.0;
            if (q > 1.0) { 
                CL_calc = (x.mass * cmd_accel.norm()) / (q * vehicle.Aref);
                CL=std::min(CL_calc,vehicle.CL_max);
                if (CL_calc>1e-6){
                cmd_accel=cmd_accel*(CL/CL_calc);
                }
                CDi = vehicle.k1 * std::pow(CL, 2);
            }

        



            double drag_mag = (vehicle.CD0 + CDi) * q * vehicle.Aref;
            
            Eigen::Vector3d ctrl_force = x.mass * cmd_accel;

            Eigen::Vector3d gravdir = -x.pos.normalized();
            Eigen::Vector3d gravity=gravdir * x.mass * CONST::M_EARTH*CONST::Gu/(x.pos.norm()*x.pos.norm());

            double thrust=0.0;
            double mdot=0.0;

            Eigen::Vector3d omega_e(0, 0, CONST::OMEGA_EARTH); 

            //Coriolis Force: -2*m*(omega x v)
            Eigen::Vector3d coriolis=-2.0 * x.mass * omega_e.cross(x.vel);

            ///Centripetal Force: -m*(omega x (omega x r))
            Eigen::Vector3d centripetal=-x.mass*omega_e.cross(omega_e.cross(x.pos));    

            Eigen::Vector3d ForceSum=gravity+(HDG*thrust)-(HDG *drag_mag) +ctrl_force+centripetal+coriolis;

            dx.vel=ForceSum / x.mass;
            
            dx.mass=-mdot; 

            return dx;
};

