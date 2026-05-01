#pragma once
#include <iostream>
#include <vector>
#include <string>
#include <memory>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <sys/stat.h>
#include <fstream>
#include <Eigen/Dense>

#include "CONST.h" 
#include "State.h"
#include "Vehicle.h"
#include "EOM_3DOF_ECFC_APN.h" 
#include "EOM_3DOF_ECFC_Target.h" 

#include "Telemetry.h"
#include "Integrator.h" 
#include "Utilities.h"

struct Missile {
    State state;
    State deriv_state;
    EOM_3DOF_ECFC_GUIDED solver; 
    Vehicle vehicle;
};

struct Target {
    State state;
    State deriv_state;
    Vehicle vehicle;
    std::string type;
    double Amag;
    double dist_init;
    double cycles;
    double period;
    EOM_3DOF_ECFC_TARGET solver;
};

struct StepResult {
    std::vector<double> observation;
    double reward;
    bool terminal;
};

class SimEnv {
public:
    double t;
    double physics_dt;
    double control_steps;
    
    double missile_velo_init;
    double r_init;
    double target_alt_init;
    double Anorm;

    double prev_range=1.0e9;
    double CPA=1.0e9;
    double reward_A= 100.0;
    double reward_B =100.0;
    double reward_cmd=-0.0001;
    double reward_crash=-100.0;

    Missile missileObj;
    Target targetObj;
    double t_manu=0.0;

    Telemetry tel;
    std::vector<data> m_history;
    std::vector<data> t_history;
    std::string debug_filename;
    bool debugFlag;

    SimEnv() {
        tel.setReference(Utilities::LLA_2_ECFC(0,0,0),Utilities::R_ECEF_2_ENU(0,0));
        debugFlag = false;
    }

    std::vector<double> get_observation() {
        std::vector<double> obs;

        Eigen::Vector3d r_rel = targetObj.state.pos-missileObj.state.pos;
        Eigen::Vector3d v_rel = targetObj.state.vel-missileObj.state.vel;
        double rmag = r_rel.norm();
        double current_alt = missileObj.state.pos.norm()-CONST::R_EARTH;
        
        Eigen::Vector3d LOS_ecfc =r_rel/(rmag + 1e-6); 
        Eigen::Vector3d LOS_rate_ecfc=r_rel.cross(v_rel) / (rmag * rmag + 1e-6);
        Eigen::Vector3d tgtAccel_ecfc=targetObj.deriv_state.vel;

        Eigen::Vector3d LOS_body = missileObj.state.quat.conjugate()*LOS_ecfc;
        Eigen::Vector3d LOS_rate_body = missileObj.state.quat.conjugate()*LOS_rate_ecfc;
        Eigen::Vector3d tgtAccel_body = missileObj.state.quat.conjugate()*tgtAccel_ecfc;

        obs.push_back(LOS_body[0]);
        obs.push_back(LOS_body[1]); 
        obs.push_back(LOS_body[2]);
        obs.push_back(LOS_rate_body[0]);
        obs.push_back(LOS_rate_body[1]); 
        obs.push_back(LOS_rate_body[2]);
        obs.push_back(rmag/100000.0); //fix
        obs.push_back(v_rel.norm() / missile_velo_init); 
        obs.push_back(tgtAccel_body[0]/Anorm);
        obs.push_back(tgtAccel_body[1]/Anorm);
        obs.push_back(tgtAccel_body[2]/Anorm);
        obs.push_back(current_alt/20000.0);//fix


        return obs;
    }

    StepResult step(std::vector<double> nn_cmd_accel) {
        StepResult SR;
        SR.terminal = false;
        SR.reward = 0.0;
        
        double range_start = (missileObj.state.pos - targetObj.state.pos).norm();
        //fixed to make EACH EPISODE SAME TIME LENGTH!!!
        double dt = (range_start < 1000.0) ? (physics_dt / 10.0) : physics_dt;
        int curr_control_steps = (range_start < 1000.0) ? (control_steps * 10) : control_steps;
        

        for (int i = 0; i < curr_control_steps; i++) {
            double dist=(missileObj.state.pos-targetObj.state.pos).norm();


            double target_cmd_y =0.0;
            double target_cmd_z = 0.0;

            if (dist<targetObj.dist_init){
                if (t_manu<(targetObj.cycles*targetObj.period)){
                    if (targetObj.type == "SINE"){
                    target_cmd_y = targetObj.Amag*std::cos(2.0*M_PI*(1.0/targetObj.period)*t_manu);
                    target_cmd_z = 0.0;
                }
                }
   
                
                t_manu+=dt;
            }
            auto target_dyn=[&](double current_t,const State& s) {
                return targetObj.solver.EOM(current_t, s, target_cmd_y,target_cmd_z);
            };
            targetObj.deriv_state = target_dyn(t, targetObj.state);
            Eigen::Vector3d t_v_old = targetObj.state.vel;
            targetObj.state = Integrator::rk4(targetObj.state,dt,t,target_dyn);
            
            Eigen::Vector3d t_v_new = targetObj.state.vel;
            if (t_v_new.norm() > 0.1 && t_v_old.norm() > 0.1) {
                Eigen::Quaterniond t_delta_q = Eigen::Quaterniond::FromTwoVectors(t_v_old.normalized(),t_v_new.normalized());
                targetObj.state.quat = t_delta_q * targetObj.state.quat;
                targetObj.state.quat.normalize();
            }
            //need to update dist after target moves!
            dist=(missileObj.state.pos-targetObj.state.pos).norm();
            if (dist < CPA) CPA = dist; // Update Closest Point of Approach
            if (missileObj.state.pos.norm() < CONST::R_EARTH || (t>10 && dist>prev_range + 0.01)) {
                SR.terminal = true;
                if (CPA <1000){
                    double V = missile_velo_init;
                    double A = target_alt_init; 
                    double R = r_init//fit from matlab
                    double Vel_expected=-60.602+(1.0761*V)-(0.089846*A)+(0.0059869* R)+(3.9296e-05*V*A)-(7.6661e-06*V*R ) +(3.4104e-06*A*R)-(0.00016934*V*V)-(6.5798e-06*A*A)-(4.9283e-07*R*R);
                    Vel_expected=std::max(75.0,Vel_expected);
                    // double exp_func = std::exp(-CPA/20.0);
                    double accuracy_reward = reward_A *std::exp(-CPA/10.0);
                    double speed_reward = reward_B *missileObj.state.vel.norm()/Vel_expected * std::exp(-CPA/2.0);
                    SR.reward = speed_reward +accuracy_reward;
                } else {
                    if (missileObj.state.pos.norm() < CONST::R_EARTH) {
                        SR.reward =reward_crash; 
                    }
                    else{
                        SR.reward =reward_crash; 
                    }
                }
                break;
            }
            prev_range = dist;


            double bias_y =nn_cmd_accel[0];
            double bias_z =nn_cmd_accel[1];

            auto missile_dyn = [&](double current_t, const State& s) {
                return missileObj.solver.EOM(
                    current_t, s, missileObj.vehicle, 
                    targetObj.state, targetObj.deriv_state.vel, 
                    bias_y, bias_z
                );
            };
            


            missileObj.deriv_state=missile_dyn(t, missileObj.state);
            Eigen::Vector3d v_old=missileObj.state.vel;
            
            missileObj.state=Integrator::rk4(missileObj.state, dt, t, missile_dyn);
            
            Eigen::Vector3d v_new = missileObj.state.vel;
            if (v_new.norm() > 0.1 && v_old.norm() > 0.1) {
                Eigen::Quaterniond delta_q = Eigen::Quaterniond::FromTwoVectors(v_old.normalized(), v_new.normalized());
                missileObj.state.quat = delta_q * missileObj.state.quat;
                missileObj.state.quat.normalize();
            }

            if (debugFlag) {
                m_history.push_back(tel.capture(t, missileObj.state,missileObj.vehicle, missileObj.deriv_state, 0.0));
                t_history.push_back(tel.capture(t, targetObj.state,targetObj.vehicle, targetObj.deriv_state, 0.0));
            }
            
            t += dt;
        }
        
        SR.observation = get_observation();
        
        if (!SR.terminal) {
            double range_end = (missileObj.state.pos-targetObj.state.pos).norm();
            double delta_range = range_start-range_end; 
            double nn_cmd_sqr =(nn_cmd_accel[0]*nn_cmd_accel[0]+nn_cmd_accel[1]*nn_cmd_accel[1]);

            SR.reward=reward_cmd*nn_cmd_sqr;
        }

        if (SR.terminal && debugFlag) {
            std::vector<std::pair<std::string, std::vector<data>>> datasets = {
                {"Missile", m_history}, {"Target", t_history}
            };
            tel.writeCSV(debug_filename, datasets);
        }

        return SR;
    }
    // RESET
    std::vector<double> reset(double missile_alt, double missile_az_deg, double missile_elev_deg, 
                              double missile_vel_ms, double target_alt_m, double target_theta_deg, double target_az_deg,
                              double target_range_m, double target_vel_ms, std::string target_manu_type,double target_manu_period, double target_manu_cycles, double target_manu_amp, 
                              double target_manu_init, bool debug = false) {
        //target_theta_deg is bearing from misile to target
        //target_manu_type is like 'sinusoid' or 'jink' etc
        //target_manu_amp is amplitude of magnitude of this manu
        //target_manu_init dist of maneuver init
        //
        debugFlag = debug;
        if (debugFlag) {
            m_history.clear();
            t_history.clear();
            mkdir("Debug", 0777); 
            std::stringstream ss;
            ss << "Debug/" << static_cast<int>(target_range_m) << "_" << static_cast<int>(missile_az_deg) << "_" << static_cast<int>(missile_elev_deg) << ".csv";
            debug_filename = ss.str();
        }

        physics_dt =0.01;
        control_steps =10;
        t = 0.0;
        r_init = target_range_m;
        missile_velo_init = missile_vel_ms;
        target_alt_init=target_alt_m;
        Anorm = 100.0;
        prev_range = 1e12;
        CPA = 1e12;
    
        missileObj.state = Utilities::SetOrbit(0, 0, missile_alt, missile_vel_ms, missile_az_deg, missile_elev_deg, 150);
        
        std::array<double,2> coords = Utilities::GetRelativeLatLon(0, 0, target_range_m, target_theta_deg);
        targetObj.state = Utilities::SetOrbit(coords[0], coords[1], target_alt_m, target_vel_ms, target_az_deg, 0, 150.0);
        
        auto init_quat = [](const State& s) {
            Eigen::Vector3d fwd=(s.vel.norm() > 0.1) ? s.vel.normalized():Eigen::Vector3d(1.0, 0.0, 0.0);
            Eigen::Vector3d down=-s.pos.normalized();
            Eigen::Vector3d right=fwd.cross(down).normalized();
            Eigen::Vector3d true_down=fwd.cross(right).normalized();
            
            Eigen::Matrix3d R;
            R.col(0) =fwd;
            R.col(1) =right;
            R.col(2) =true_down;
            return Eigen::Quaterniond(R);
        };
        
        missileObj.state.quat =init_quat(missileObj.state);
        targetObj.state.quat =init_quat(targetObj.state);

        missileObj.vehicle.Aref =0.020;
        missileObj.vehicle.CD0 = 0.3;
        missileObj.vehicle.g_limit = 35.0;
        missileObj.vehicle.CL_max=10.0;
        missileObj.vehicle.k1=0.15;


        missileObj.solver.APN_gain = 3.0;
        missileObj.solver.blind_mode =false;
        missileObj.solver.saved_accel = Eigen::Vector3d::Zero();
        targetObj.type = target_manu_type;
        targetObj.Amag= target_manu_amp;
        targetObj.dist_init=target_manu_init;
        targetObj.cycles = target_manu_cycles;
        targetObj.period=target_manu_period;
        targetObj.deriv_state.vel = Eigen::Vector3d::Zero();
        t_manu =0.0;

        return get_observation();
    }
};