#pragma once
#include <cmath>
#include "CONST.h"
#include <iostream>

class AtmosState {
    public:
    double T; 
    double P;    
    double rho;    
    double a; //sos m/s
};

class Atmos {
    public:
    
    
    const double g0 = CONST::G;
    const double R_gas = CONST::R_AIR; 
    const double Gamma = CONST::GAMMA_AIR;
    const double EarthRadius = 6356766.0; //model parameters not the radius used in CONST 

    // Returns atmospheric properties at a given GEOMETRIC altitude (z)
    AtmosState getProps(double z_geometric) {
        

        double h = (EarthRadius * z_geometric) / (EarthRadius + z_geometric);

        int layer = 0;
        if (h < 11000.0) layer = 0;     
        else if (h <20000.0) layer = 1;   
        else if (h < 32000.0) layer = 2;    
        else if (h < 47000.0) layer= 3;    
        else if (h <51000.0) layer=4;    
        else if (h < 71000.0) layer = 5;     
        else if (h< 84852.0) layer = 6;    
        else layer = 6; 

        const double h_b[]={0, 11000, 20000, 32000, 47000, 51000, 71000};
        const double T_b[]={288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65};
        const double P_b[]={101325.0, 22632.10, 5474.89, 868.02, 110.91, 66.94, 3.96};
        const double L_b[]={-0.0065, 0.0, 0.0010, 0.0028, 0.0, -0.0028, -0.0020};

        double dh = h - h_b[layer];
        double T = T_b[layer] + L_b[layer] * dh;

        double P = 0.0;
        if (std::abs(L_b[layer]) < 1e-9) {
            // Isothermal Layer (Lapse rate is 0) - Exponential equation
            P = P_b[layer] * std::exp((-g0 * dh) / (R_gas * T_b[layer]));
        } else {
            // Non-Isothermal Layer - Power equation
            double exponent = -g0 / (R_gas * L_b[layer]);
            P = P_b[layer] * std::pow((T_b[layer] + L_b[layer] * dh) / T_b[layer], exponent);
        }

        double rho=P/(R_gas * T);

        double a=std::sqrt(Gamma * R_gas *T);

        return {T, P, rho, a};
    }
};