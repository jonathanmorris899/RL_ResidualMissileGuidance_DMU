#pragma once
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <Eigen/Dense>
#include <utility> // for std::pair

#include "State.h"
#include "Vehicle.h"
#include "Atmos.h"
#include "CONST.h"

struct data {
    double t;
    State state;        // Position, Velocity, Mass
    
    // Derived Data
    double mach;
    double dynamic_pressure; // q
    double thrust_N;
    double drag_N;
    double g_load;      // Total Gs pulled
    double cmd_g_load;  // Commanded Gs (Guidance)
    Eigen::Vector3d drag_vec;
    Eigen::Vector3d thrust_vec;
    double lat;
    double lon;
    double alt;
    Eigen::Vector3d enu_pos;
    Eigen::Vector3d enu_vel;

    double roll_deg;
    double pitch_deg;
    double yaw_deg;
};


class Telemetry {
private:
    Atmos atmo_model; 
    Eigen::Vector3d ref_pos_ecef = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_ecef2enu = Eigen::Matrix3d::Identity();
    bool has_ref = false;

public:
    void setReference(const Eigen::Vector3d& ref, const Eigen::Matrix3d& R) {
        ref_pos_ecef = ref;
        R_ecef2enu = R;
        has_ref = true;
    }

    data capture(double t, const State& x, const Vehicle& vehicle, const State& dx, double cmd_accel_mag = 0.0) {
        data log;
        log.t = t;
        log.state = x;

        double r = x.pos.norm();
        double alt = r - CONST::R_EARTH;
        AtmosState env = atmo_model.getProps(alt);
        
        double vmag = x.vel.norm();
        log.mach = (env.a > 0.1) ? (vmag / env.a) : 0.0;
        log.dynamic_pressure =0.5*env.rho*vmag*vmag;


        log.thrust_N = 0;
        
        Eigen::Vector3d heading = (vmag > 1e-6) ? x.vel.normalized() : x.pos.normalized();
        Eigen::Vector3d HDG;

        if (vmag > 1e-6) {
            HDG = x.vel / vmag;
        } else {
            HDG = x.pos.normalized();
        }
        log.thrust_vec = heading * log.thrust_N;


        double drag_force =0;
        log.drag_N = drag_force;
        log.drag_vec = -heading*drag_force;

        log.g_load = dx.vel.norm() / CONST::G;
        log.cmd_g_load = cmd_accel_mag / CONST::G;

        log.lat = std::asin(x.pos.z()/r)*180.0/M_PI;
        log.lon = std::atan2(x.pos.y(),x.pos.x())*180.0/M_PI;

        log.alt = alt;

        if (has_ref) {
            log.enu_pos = R_ecef2enu * (x.pos - ref_pos_ecef);
            log.enu_vel = R_ecef2enu * x.vel;
        } else {
            log.enu_pos.setZero();
            log.enu_vel.setZero();
        }
        if (has_ref) {
            log.enu_pos = R_ecef2enu * (x.pos - ref_pos_ecef);
            log.enu_vel = R_ecef2enu * x.vel;
        } else {
            log.enu_pos.setZero();
            log.enu_vel.setZero();
        }


        Eigen::Vector3d euler = x.quat.toRotationMatrix().canonicalEulerAngles(2, 1, 0); 
        log.yaw_deg   = euler[0]*180.0/M_PI;
        log.pitch_deg = euler[1]*180.0/M_PI;
        log.roll_deg  = euler[2]*180.0/M_PI;

        return log;
        return log;
    }

    void writeCSV(const std::string& filename, const std::vector<data>& history) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Error opening log file: " << filename << std::endl;
            return;
        }

        file << std::fixed << std::setprecision(16);
file << "Time,X_ECEF,Y_ECEF,Z_ECEF,Vx,Vy,Vz,Mass,Mach,Thrust_N,Drag_N,G_Load,Cmd_G_Load,Lat_deg,Lon_deg,Alt_m,ENU_X,ENU_Y,ENU_Z,ENU_Vx,ENU_Vy,ENU_Vz,Roll_deg,Pitch_deg,Yaw_deg\n";
        for (const data& entry : history) {
            const State& s = entry.state;
            file << entry.t << ","
                 << s.pos.x() << "," << s.pos.y() << "," << s.pos.z() << ","
                 << s.vel.x() << "," << s.vel.y() << "," << s.vel.z() << ","
                 << s.mass << ","
                 << entry.mach << ","
                 << entry.thrust_N << ","
                 << entry.drag_N << ","
                 << entry.g_load << ","
                 << entry.cmd_g_load << ","
                 << entry.lat << ","
                 << entry.lon << ","
                 << entry.alt << ","
                 << entry.enu_pos.x() << "," << entry.enu_pos.y() << "," << entry.enu_pos.z() << ","
                 << entry.enu_vel.x() << "," << entry.enu_vel.y() << "," << entry.enu_vel.z() << "\n"
                 << entry.roll_deg << "," << entry.pitch_deg << "," << entry.yaw_deg << "\n";
        }
        std::cout << "Logged " << history.size() << " steps to " << filename << std::endl;
        file.flush(); 
        file.close();
    }

    void writeCSV(const std::string& filename, const std::vector<std::pair<std::string, std::vector<data>>>& datasets) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Error opening log file: " << filename << std::endl;
            return;
        }

        file << std::fixed << std::setprecision(16);

file << "Time,Entity,X_ECEF,Y_ECEF,Z_ECEF,Vx,Vy,Vz,Mass,Mach,Thrust_N,Drag_N,G_Load,Cmd_G_Load,Lat_deg,Lon_deg,Alt_m,ENU_X,ENU_Y,ENU_Z,ENU_Vx,ENU_Vy,ENU_Vz,Roll_deg,Pitch_deg,Yaw_deg\n";        for (const auto& dataset : datasets) {
            std::string name = dataset.first;
            const std::vector<data>& history = dataset.second;

            for (const data& entry : history) {
                const State& s = entry.state;
                file << entry.t << "," << name << ","
                     << s.pos.x() << "," << s.pos.y() << "," << s.pos.z() << ","
                     << s.vel.x() << "," << s.vel.y() << "," << s.vel.z() << ","
                     << s.mass << ","
                     << entry.mach << ","
                     << entry.thrust_N << ","
                     << entry.drag_N << ","
                     << entry.g_load << ","
                     << entry.cmd_g_load << ","
                     << entry.lat << ","
                     << entry.lon << ","
                     << entry.alt << ","
                     << entry.enu_pos.x() << "," << entry.enu_pos.y() << "," << entry.enu_pos.z() << ","
                     << entry.enu_vel.x() << "," << entry.enu_vel.y() << "," << entry.enu_vel.z() << ","
                     << entry.roll_deg << "," << entry.pitch_deg << "," << entry.yaw_deg << "\n";
            }
        }
        std::cout << "Logged " << datasets.size() << " entities to " << filename << std::endl;
        file.flush();
        file.close();
    }
};