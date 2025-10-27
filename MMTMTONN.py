
# -*- coding: utf-8 -*-
"""
# Multi�materials topology optimization using deep neural network for coupled thermo�mechanical problems
# Authors : Md. Imrul Reza Shishir, Alireza Tabarraei
# Affliation : Multiscale Material Modelding Labratory, Department of Mechanical Engineering and Engineering Science, The University of North Carolina at Charlotte, Charlotte, NC 28223, USA
# Corresponding Author : atabarra@uncc.edu , mshishir@uncc.edu (imrul.reza.shishir@gmail.com)
# Submitted to Computers & Structures Volume 291, 15 January 2024, 107218
# Received 25 March 2023, Accepted 29 October 2023, Available online 16 November 2023
# For academic purposes only

@author: imrul

"""

# We begin by importing the necessary libraries
import time
start_x = time.time()

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import colors
from mpl_toolkits.axes_grid1 import host_subplot
import mpl_toolkits.axisartist as AA

#import resource

import jax
import jax.numpy as jnp
from jax import jit, grad, random, jacfwd, value_and_grad
from jax.example_libraries import stax, optimizers
from functools import partial
import jax
jax.config.update("jax_enable_x64", True)

import jax.profiler

from network import TopNet


np.random.seed(0) 
rand_key = random.PRNGKey(0); # reproducibility

class FESolver:#把网格、材料、边界条件装起来，给定密度场 ρ 就完成一次有限元求解，并把目标值 J（和逐单元值）算出来，供外面的优化器（训练 NN）使用。
  def __init__(self, mesh, material, bc):#保存网格、材料、边界条件等，并把核心求解函数 objective(...) JIT 编译成 objectiveHandle 以便反复调用。
    self.mesh = mesh;#包含单元节点、坐标、自由度；
    self.bc = bc;#保存边界节点索引和载荷向量
    self.material = material;
    self.objectiveHandle = jit(self.objective)
  #-----------------------# 
  def objective(self, rho):
    @jit
    def youngsModulus(rho):
      Y = self.material['Emin'] + (self.material['Emax']-self.material['Emin'])*(rho+0.001)**self.material['penal'];#材料插值函数
      # Y =(rho)**self.material['penal']
      return Y;

    '''
    #-----------------------#
    @jit
    # Code snippet 2.8
    def youngsModulus(rho): # RAMP
        S = 3. # RAMP param
        Y = 0.001*self.material['Emax'] + self.material['Emax']*(rho/ (1.+S*(1.-rho)) )
        return Y
    '''

    #----------------------------------------------------------------------------------------------#
    #-----------------------#
    @jit
    def assembleKthx(Y):
      K = jnp.zeros((self.mesh['ndof4'], self.mesh['ndof4']),dtype=float);#创建一个尺寸为 [自由度总数 × 自由度总数] 的 全局刚度矩阵 K，初始值全为 0。
      kflat_t = (self.material['KEth'].flatten()[np.newaxis]).T 
      sK = (kflat_t*Y).T.flatten();
      K = K.at[iK4x, jK4x].add(sK);#用索引表 iK4, jK4 把局部单元矩阵累加到全局矩阵中
      # K = jax.ops.index_add(K, idx4x, sK);
      return K;

    #-----------------------#
    @jit
    def assembleKthy(Y):
      K = jnp.zeros((self.mesh['ndof4'], self.mesh['ndof4']),dtype=float);
      kflat_t = (self.material['KEth'].flatten()[np.newaxis]).T 
      sK = (kflat_t*Y).T.flatten();
      K = K = K.at[iK4y, jK4y].add(sK); 
      # K = jax.ops.index_add(K, idx4y, sK);
      return K;

    #-----------------------#  
    @jit
    def ForceFth(Kth):
      # Apply BC for Thermal Boundary应用热边界的边界条件（BC）
      Fth = jnp.zeros(self.mesh['ndof4'],dtype=float)
      
      # Bondary conditions边界条件
      if (self.bc['exampleName']== 'TipCantilever'): # tip cantilever
        Fth = Fth.at[self.bc['leftth']].set(self.bc['q'])
        Fth = Fth.at[self.bc['rightth']].set(self.bc['Tsink'])
        Fth = Fth.at[self.bc['topth']].set(self.bc['Tsink'])
        Fth = Fth.at[self.bc['bottomth']].set(self.bc['Tsink'])

        Kth = Kth.at[self.bc['bottomth'],:].set(0)
        Kth = Kth.at[self.bc['bottomth'],self.bc['bottomth']].set(1)  

      elif (self.bc['exampleName']== 'ThermoMecha'):
        Fth = Fth.at[self.bc['leftth']].set(0)
        Fth = Fth.at[self.bc['rightth']].set(0)
        Fth = Fth.at[self.bc['topth']].set(self.bc['q'])
        Fth = Fth.at[self.bc['bottomth']].set(self.bc['Tsink'])

        Kth = Kth.at[self.bc['bottomth'],:].set(0)
        Kth = Kth.at[self.bc['bottomth'],self.bc['bottomth']].set(1)  
      return Kth, Fth;

    #-----------------------#
    @jit
    def solveUth(Kth,Fth):
      # Solve thermal Temperature field求解热温度场
      Uth = jnp.zeros(self.mesh['ndof4'],dtype=float)#初始化温度场向量
      Uth = jax.scipy.linalg.solve(Kth, Fth);#返回温度分布结果
      return Uth;

    #----------------------------------------------------------------------------------------------#
    #-----------------------#
    @jit
    def assembleKm(Y):#组装全局力学刚度矩阵
      K = jnp.zeros((self.mesh['ndof8'], self.mesh['ndof8']),dtype=float);
      kflat_t = (self.material['KEm'].flatten()[np.newaxis]).T 
      sK = (kflat_t*Y).T.flatten();
      K = K = K.at[iK8, jK8].add(sK); 
      # K = jax.ops.index_add(K, idx8, sK);
      return K;

    #-----------------------#
    @jit
    def ForceFm(Uth,Y):
      #-----------------------#
      # Define fixed external load in the mechanical load vector定义机械载荷向量中的固定外载荷
      Fp = jnp.zeros(self.mesh['ndof8'],dtype=float)

      # Mechanical Bondary conditions机械边界条件
      if (self.bc['exampleName'] == 'TipCantilever'): # tip cantilever
        if (self.bc['load_orien'] == 0):
          if (self.mesh['nely']+1) % 2 == 0:# 节点数为偶数 → 顶、底各施一半力
            Fp = Fp.at[(2*(self.mesh['nely']+1)*(self.mesh['nelx'])+self.mesh['nely']-1).astype(int)].set(-self.bc['force']/2)
            Fp = Fp.at[(2*(self.mesh['nely']+1)*(self.mesh['nelx'])+self.mesh['nely']+1).astype(int)].set(-self.bc['force']/2)
          else:# 节点数为奇数 → 中间节点直接施力
            Fp = Fp.at[(2*(self.mesh['nely']+1)*(self.mesh['nelx'])+self.mesh['nely']-1).astype(int)].set(-self.bc['force'])
            #判断方向为水平
        elif (self.bc['load_orien'] == 1):
            Fp = Fp.at[(2*(mesh['nely']+1)*(mesh['nelx']+1)-1).astype(int)].set(-self.bc['force'])

        elif (self.bc['load_orien'] == 2):
          if (self.mesh['nelx']+1) % 2 == 0:
            Fp = Fp.at[(2*(mesh['nely']+1)*(mesh['nelx']+1)-1).astype(int)].set(-self.bc['force'])
          else:
            Fp = Fp.at[(2*(mesh['nely']+1)*(mesh['nelx']+1)-1).astype(int)].set(-self.bc['force'])

      elif (self.bc['exampleName']== 'ThermoMecha'):
        if (self.bc['load_orien'] == 0): # DEFINE MECHANICAL LOADS: force unit load at center and half load in two quater distance from end定义机械载荷：在中心施加单位力载荷，在距端部四分之一距离的两个位置各施加半载荷。
          # DEFINE MECHANICAL LOADS: force unit load at center and half load in two quater distance from end
          if (self.mesh['nelx']+1) % 2 ==0:
              Fp = Fp.at[(self.mesh['ndof8']/2-1).astype(int)].set(-self.bc['force']/2)
              Fp = Fp.at[(self.mesh['ndof8']/2+2*(self.mesh['nely']+1)-1).astype(int)].set(-self.bc['force']/2)
              L14 = jnp.ceil((self.mesh['nelx']+1)/4)
              Fp = Fp.at[(2*(self.mesh['nely']+1)*(L14)-1).astype(int)].set(-self.bc['force']/2)
              L34 = jnp.ceil(3*self.mesh['nelx']/4)
              Fp = Fp.at[(2*(self.mesh['nely']+1)*(L34+1)-1).astype(int)].set(-self.bc['force']/2)
          else:
              Fp = Fp.at[(self.mesh['ndof8']/2+1+2*jnp.floor((self.mesh['nely']+1)/2)-1).astype(int)].set(-self.bc['force'])
              L14 = jnp.floor(self.mesh['nelx']/4)
              Fp = Fp.at[(2*(self.mesh['nely']+1)*(L14+1)-1).astype(int)].set(-self.bc['force']/2)
              L34 = jnp.ceil(3*self.mesh['nelx']/4)
              Fp = Fp.at[(2*(self.mesh['nely']+1)*(L34+1)-1).astype(int)].set(-self.bc['force']/2)

        elif (self.bc['load_orien'] == 1): # DEFINE MECHANICAL LOADS: Single central load
          # DEFINE MECHANICAL LOADS: Single central load
          if (self.mesh['nelx']+1) % 2 ==0:
              Fp = Fp.at[(2*(self.mesh['nely']+1)*(self.mesh['nelx']+1)/2-1).astype(int)].set(-self.bc['force']/2)
              Fp = Fp.at[(2*(self.mesh['nely']+1)*(self.mesh['nelx']+1)/2+2*(self.mesh['nely']+1)-1).astype(int)].set(-self.bc['force']/2)

          else:
              Fp = Fp.at[(2*(self.mesh['nely']+1)*(self.mesh['nelx']+1)/2+1+2*jnp.floor((self.mesh['nely']+1)/2)-1).astype(int)].set(-self.bc['force'])

        elif (self.bc['load_orien'] == 2): # DEFINE MECHANICAL LOADS: distributed load over the length force divided bottom node (except fixed load at both end)
          # DEFINE MECHANICAL LOADS: distributed load over the length force divided bottom node (except fixed load at both end) 
          bottomm = np.asarray(range(4*self.mesh['nely']+3,2*(self.mesh['nely']+1)*(self.mesh['nelx']+1)-2*(self.mesh['nely']+1),2*(self.mesh['nely']+1)))
          Fp = Fp.at[bottomm.astype(int)].set(-self.bc['force']*10/(self.mesh['nelx']))


      #-----------------------#
      # Define thermal expamsion effect in the mechanical load vector在机械载荷向量中定义热膨胀效应

      Feps = jnp.zeros(self.mesh['ndof8'],dtype=float);#初始化热膨胀载荷向量
      sFeps = (Y*jnp.dot(self.material['CEthm'], ((Uth[edofMat4]-Tref).T))).flatten(order='F')
      # Feps = jax.ops.index_add(Feps, jax.ops.index[edofMat8.flatten().astype(int)], sFeps);
      Feps = Feps.at[edofMat8.flatten().astype(int)].add(sFeps);


      #-----------------------#
      Fm = Fp + Feps
      return Fm, Fp, Feps;

    #-----------------------#
    @jit
    def solveUm(Km,Fm):
      # eliminate fixed dofs for solving sys of eqns
      Um_free = jax.scipy.linalg.solve(Km[self.bc['freedofsm'],:][:,self.bc['freedofsm']], Fm[self.bc['freedofsm']]);#提取未约束的自由度求解这些自由度的位移；固定自由度（边界）不参与求解。

      Um = jnp.zeros((self.mesh['ndof8']),dtype=float);
      Um = Um.at[self.bc['freedofsm']].set(Um_free.reshape(-1));#把刚才求得的自由度位移填回到总位移向量中。
      # Um = jax.ops.index_update(Um, self.bc['freedofsm'], Um_free.reshape(-1)); # homog bc wherev fixed
      return Um;

    #----------------------------------------------------------------------------------------------#
    #-----------------------#
    #-----------------------#
    @jit
    def computeCompliance(Y,Km, Um):#柔度
      J = jnp.dot(Um.T, jnp.dot(Km,Um));#全局柔度（一个标量）
      Jx= jnp.multiply(Y, jnp.sum(jnp.multiply(jnp.dot(Um[edofMat8].reshape((self.mesh['numElems'],8)),self.material['KEm']),Um[edofMat8].reshape((self.mesh['numElems'],8)) ), axis = 1));
      #每个单元的柔度贡献
      return J, Jx;

    #----------------------------------------------------------------------------------------------#
    #-----------------------#
     #求解全局电导率矩阵和温度场#
    Ythx = jnp.ones(self.mesh['nelx'])*100;
    Kthx = assembleKthx(Ythx);
    Ythy = youngsModulus(jnp.reshape(jnp.reshape(rho,(self.mesh['nely'],self.mesh['nelx']),order="F")[1:][:],(self.mesh['nely']*self.mesh['nelx']-self.mesh['nelx']),order="F"));
    Kthy = assembleKthy(Ythy);
    Kth = Kthx + Kthy
    # Apply BC for Thermal Boundary
    Kth, Fth = ForceFth(Kth);  

    ## SolveTemperature field ###
    Uth = solveUth(Kth,Fth);

    #----------------------------------------------------------------------------------------------#
    #-----------------------#
    ### Solving Global stiffness matrix, displacement field, mechanical load vector, and thermal expansion effects ###求解整体刚度矩阵、位移场、机械载荷向量以及热膨胀效应
    Y = youngsModulus(rho.flatten(order='F'));
    Km = assembleKm(Y);
    Fm, Fp, Feps = ForceFm(Uth,Y)
    Um = solveUm(Km,Fm);

    #----------------------------------------------------------------------------------------------#
    #-----------------------#
    ### Solving adjoint vector ###
    #-----------------------#
    J, Jx = computeCompliance(Y, Km, Um);
        
    return J, Jx;

# Next we populate the domain with points. 接下来，我们在域中填充点。
# These points are processed by the NN这些点由神经网络（NN）处理
def generatePointsInsideDomain(mesh, res = 1):#生成神经网络输入点坐标 (x, y)
  # args: Mesh is dictionary containing nelx, nely, elemSize...
  # res is the number of points per elemres 是每个元素的点数
  # returns an array of size (numpts X 2)
  xy = np.zeros((res*mesh['nelx']*res*mesh['nely'],2));#创建一个二维数组 xy 存放所有点的坐标；(res×nelx)×(res×nely)
  ctr = 0;
  for i in range(res*mesh['nelx']):
    for j in range(res*mesh['nely']):
      xy[ctr,0] = (i + 0.5)/(res*mesh['elemSize'][0]);
      xy[ctr,1] = (j + 0.5)/(res*mesh['elemSize'][1]);
      ctr += 1;
  return xy;

# with the mesh sprecified, we can now calc 指定网格后，我们现在可以计算
# info wrt connectivity and node numbering关于连接性和节点编号的信息
def getMeshStructure(mesh):#网格装配的“一次性索引生成器”
  # returns edofMat: array of size (numElemsX8) with 
  # the global dof of each elem
  # idx: A tuple informing the position for assembly of computed entries 
  edofMat4x=np.zeros((mesh['nelx'],4),dtype=int)
  edofMat4y=np.zeros(((mesh['nelx']*mesh['nely']-mesh['nelx']),4),dtype=int)
  edofMat4=np.zeros((mesh['nelx']*mesh['nely'],4),dtype=int)
  edofMat8=np.zeros((mesh['nelx']*mesh['nely'],8),dtype=int)
  for elx in range(mesh['nelx']):
    for ely in range(mesh['nely']):
      el = ely+elx*mesh['nely']
      n1=(mesh['nely']+1)*elx+ely
      n2=(mesh['nely']+1)*(elx+1)+ely
      edofMat4[el,:] = np.array( [n1+1, n2+1, n2, n1])
      edofMat8[el,:] = np.array([2*n1+2, 2*n1+3, 2*n2+2, 2*n2+3,2*n2, 2*n2+1, 2*n1, 2*n1+1]);
      if ely ==0:
        edofMat4x[elx,:] = np.array( [n1+1, n2+1, n2, n1])
      else:
        el1 = ely+elx*mesh['nely']-elx-1
        edofMat4y[el1,:] = np.array( [n1+1, n2+1, n2, n1])

  iK4x = tuple(np.kron(edofMat4x,np.ones((4,1))).flatten().astype(int))#生成全局刚度矩阵装配时使用的行列索引。
  jK4x = tuple(np.kron(edofMat4x,np.ones((1,4))).flatten().astype(int))
  iK4y = tuple(np.kron(edofMat4y,np.ones((4,1))).flatten().astype(int))
  jK4y = tuple(np.kron(edofMat4y,np.ones((1,4))).flatten().astype(int))
  iK4 = tuple(np.kron(edofMat4,np.ones((4,1))).flatten().astype(int))
  jK4 = tuple(np.kron(edofMat4,np.ones((1,4))).flatten().astype(int))
  iK8 = tuple(np.kron(edofMat8,np.ones((8,1))).flatten().astype(int))
  jK8 = tuple(np.kron(edofMat8,np.ones((1,8))).flatten().astype(int))
  # idx4x = jax.ops.index[iK4x,jK4x]
  # idx4y = jax.ops.index[iK4y,jK4y]
  # idx4 = jax.ops.index[iK4,jK4]
  # idx8 = jax.ops.index[iK8,jK8]

  return edofMat4x, edofMat4y, edofMat4, edofMat8, iK4x, jK4x , iK4y, jK4y , iK4, jK4 , iK8, jK8;

#-----------------------#
def getBMatrix(mesh, xi, eta):#应变–位移矩阵（B矩阵）计算模块。
  dx, dy = mesh['elemSize'][0], mesh['elemSize'][1];
  B = np.zeros((3,8));
  r1 = np.array([(2.*(eta/4. - 1./4.))/dx, -(2.*(eta/4. - 1./4))/dx,\
                  (2.*(eta/4. + 1./4))/dx,\
                  -(2.*(eta/4. + 1./4))/dx]).reshape(-1);
  r2 = np.array([(2.*(xi/4. - 1./4))/dy, -(2.*(xi/4. + 1./4))/dy,\
                  (2.*(xi/4. + 1./4))/dy, -(2.*(xi/4. - 1./4))/dy])
  
  B = [[r1[0], 0., r1[1], 0., r1[2], 0., r1[3], 0.],\
        [0., r2[0], 0., r2[1], 0., r2[2], 0., r2[3]],\
        [r2[0], r1[0], r2[1], r1[1], r2[2], r1[2], r2[3], r1[3]]];

  return jnp.array(B);

# with the material defined, we can now calculate the base constitutive matrix定义好材料后，我们现在就可以计算基础本构矩阵了。
def getD0(material):
  # the base constitutive matrix assumes unit 基础本构矩阵采用单位（形式）
  #area element with E = 1. and nu prescribed.给定 E=1 且泊松比的区域单元
  # the material is also assumed to be isotropic.
  # returns a matrix of size (8X8)
  E = material['Emax']
  nu = material['nu'];
  k = material['k'];
  alpha_th = material['alpha_th'];
  K=np.array([1/2-nu/6,1/8+nu/8,-1/4-nu/12,-1/8+3*nu/8,-1/4+nu/12,-1/8-nu/8,nu/6,1/8-3*nu/8])
  KEm = E/(1-nu**2)*np.array([ [K[0], K[1], K[2], K[3], K[4], K[5], K[6], K[7]],
                              [K[1], K[0], K[7], K[6], K[5], K[4], K[3], K[2]],
                              [K[2], K[7], K[0], K[5], K[6], K[3], K[4], K[1]],
                              [K[3], K[6], K[5], K[0], K[7], K[2], K[1], K[4]],
                              [K[4], K[5], K[6], K[7], K[0], K[1], K[2], K[3]],
                              [K[5], K[4], K[3], K[2], K[1], K[0], K[7], K[6]],
                              [K[6], K[3], K[4], K[1], K[2], K[7], K[0], K[5]],
                              [K[7], K[2], K[1], K[4], K[3], K[6], K[5], K[0]] ])
  KEth = k/6*np.array([ [4, -1, -2, -1],
                        [-1, 4, -1, -2],
                        [-2, -1, 4, -1],
                        [-1, -2, -1, 4]])
  CEthm = (E*alpha_th/(12*(1-nu)))*np.array([ [-2, -2, -1, -1], 
                                          [-2, -1, -1, -2], 
                                          [2, 2, 1, 1], 
                                          [-1, -2, -2, -1], 
                                          [1, 1, 2, 2], 
                                          [1, 2, 2, 1], 
                                          [-1, -1, -2, -2], 
                                          [2, 1, 1, 2] ])

  return KEm, KEth, CEthm;

def BndrNode(exampleName):
    #  ~~~~~~~~~~~~ Examples ~~~~~~~~~~~~~#
    if(exampleName == 'TipCantilever'): # tip cantilever
        topth = np.asarray(range(0,(mesh['nely']+1)*mesh['nelx']+1,mesh['nely']+1)) 
        bottomth = np.asarray(range(mesh['nely'],(mesh['nely']+1)*(mesh['nelx']+1),mesh['nely']+1))
        leftth = np.asarray(range(0,mesh['nely']+1))
        rightth = np.asarray(range((mesh['nely']+1)*mesh['nelx'],(mesh['nely']+1)*(mesh['nelx']+1)))
        
        # Define free and fixed degrees of freedoms of thermal load定义热载荷的自由自由度和固定自由度
        fixeddofsth = np.unique(np.concatenate((leftth,rightth,topth,bottomth), axis=0))
        alldofsth = np.asarray(range(0,(mesh['nelx']+1)*(mesh['nely']+1)))
        freedofsth = np.setdiff1d(alldofsth,fixeddofsth)
        
        # Define free and fixed degrees of freedoms of mechanical load
        alldofsm = np.arange(2*(mesh['nelx']+1)*(mesh['nely']+1))
        fixeddofsm =   np.union1d(np.asarray(range(0,2*(mesh['nely']+1))))
        freedofsm = np.setdiff1d(alldofsm,fixeddofsm)

        
    elif(exampleName == 'ThermoMecha'): # 
        topth = np.asarray(range(0,(mesh['nely']+1)*mesh['nelx']+1,mesh['nely']+1)) 
        bottomth = np.asarray(range(mesh['nely'],(mesh['nely']+1)*(mesh['nelx']+1),mesh['nely']+1))
        leftth = np.asarray(range(0,mesh['nely']+1))
        rightth = np.asarray(range((mesh['nely']+1)*mesh['nelx'],(mesh['nely']+1)*(mesh['nelx']+1)))
        
        # Define free and fixed degrees of freedoms of thermal load
        fixeddofsth = np.unique(np.concatenate((leftth,rightth,topth,bottomth), axis=0))
        alldofsth = np.asarray(range(0,(mesh['nelx']+1)*(mesh['nely']+1)))
        freedofsth = np.setdiff1d(alldofsth,fixeddofsth)
        
        # Define free and fixed degrees of freedoms of mechanical load
        alldofsm = np.arange(2*(mesh['nelx']+1)*(mesh['nely']+1))
        fixeddofsm =   np.union1d(np.asarray(range(0,2*(mesh['nely']+1))),np.asarray(range(2*(mesh['nely']+1)*(mesh['nelx']),2*(mesh['nely']+1)*(mesh['nelx']+1))))
        freedofsm = np.setdiff1d(alldofsm,fixeddofsm)
    
    return topth, bottomth, leftth, rightth, alldofsth, freedofsth, fixeddofsth, alldofsm, freedofsm, fixeddofsm

def imposeSymmetry(xy, mesh, bc):
  if(bc['symYAxis']):# 检查是否沿X轴施加对称性
    xv = xy[:,0].at[ np.arange(len(xy[:,0])) ].set( 0.5*mesh['nelx'] + jnp.abs( xy[:,0] - 0.5*mesh['nelx']) );
    # xv = jax.ops.index_update(xy[:,0],index[:], 0.5*mesh['nelx'] + jnp.abs( xy[:,0] - 0.5*mesh['nelx']) );
  else:
    xv = xy[:,0]
  if(bc['symXAxis']):
    yv = xy[:,1].at[ np.arange(len(xy[:,1])) ].set( 0.5*mesh['nely'] + jnp.abs( xy[:,1] - 0.5*mesh['nely']) );
    # yv = jax.ops.index_update(xy[:,1],index[:], 0.5*mesh['nely'] + jnp.abs( xy[:,1] - 0.5*mesh['nely']) );
  else:
    yv = xy[:,1]
  xy = jnp.stack((xv,yv)).T;
  return xy;

#-------FOURIER LENGTH SCALE-----------#
def computeFourierMap(mesh, fourierMap):
  # compute the map
  coordnMapSize = (mesh['ndim'], fourierMap['numTerms'])#确定了 Fourier 映射矩阵的大小，它包含了每个点的 坐标映射信息。
  freqSign = np.random.choice([-1.,1.], coordnMapSize)#生成一个标准化的 均匀分布 随机数数组，范围从 0 到 1。
  stdUniform = np.random.uniform(0.,1., coordnMapSize) 
  wmin = 1./(2*fourierMap['maxRadiusFn'])#计算最小与最大尺度因子
  wmax = 1./(2*fourierMap['minRadiusFn']) # w~1/R
  wu = wmin +  (wmax - wmin)*stdUniform
  coordnMap = np.einsum('ij,ij->ij', freqSign, wu)
  return coordnMap

#-----------------#
def applyFourierMap(xyElems, fourierMap):
  if(fourierMap['isOn']):
    c = jnp.cos(2*np.pi*jnp.einsum('ij,jk->ik', xyElems, fourierMap['map']));
    s = jnp.sin(2*np.pi*jnp.einsum('ij,jk->ik', xyElems, fourierMap['map']));
    xy = jnp.concatenate((c, s), axis = 1);
    return xy;
  else:
    return xyElems;

def optimizeDesign(xy, optParams, mesh, material, bc, fourierMap, nnspec):
  FE = FESolver(mesh, material, bc)
  # input projection
  if(fourierMap['isOn']):
   xy = applyFourierMap(xy, fourierMap)
  nnspec['inputDim'] =  xy.shape[1]
  topNet = TopNet(nnspec)
  # make the NN
  #   init_fn, applyNN = makeNetwork(nnspec);
  #   fwdNN = jit(lambda nnwts, x: applyNN(nnwts, x));
  #   _, params = init_fn(rand_key, (-1, xy.shape[1]));
  # optimizer
  opt_init, opt_update, get_params = optimizers.adam(optParams['learningRate']);
  opt_state = opt_init(topNet.wts);
  opt_update = jit(opt_update);
  
  # fwd once to get J0-scaling param
  density0  = topNet.forward(get_params(opt_state), xy)
  J0, Jx0 = FE.objectiveHandle(density0.reshape(-1));#

  History_J = np.zeros((optParams['maxEpochs'],4))#用来记录优化过程中每次迭代的目标函数值J和相关指标
  densityOld =density0;#用来保存上一轮优化的密度场（用于计算体积分数的变化）
  volchange = 1;#用来检测体积变化（如果体积变化过大，可能需要调整学习率或采取其他措施）

  # loss function损失函数
  def computeLoss(nnwts):
    density  = topNet.forward(nnwts, xy)#通过神经网络计算得到的 设计域的密度场，即每个点的物质分布
    volcons = (jnp.mean(density)/optParams['desiredVolumeFraction'])- 1.#计算体积分数约束（volume fraction constraint），即设计域的总材料占比与目标材料占比的差异。
    J, Jx = FE.objectiveHandle(density.reshape(-1));

    if(optParams['lossMethod']['type'] == 'penalty'):
      alpha = optParams['lossMethod']['alpha0'] + \
              epoch*optParams['lossMethod']['delAlpha']; # penalty method
      loss = Jx.sum()/Jx0.sum() + alpha*volcons**2;
    if(optParams['lossMethod']['type'] == 'logBarrier'):
      t = optParams['lossMethod']['t0']* \
                        optParams['lossMethod']['mu']**epoch;
      if(volcons < (-1/t**2)):
        psi = -jnp.log(-volcons)/t;
      else:
        psi = t*volcons - jnp.log(1/t**2)/t + 1/t;
      loss = Jx.sum()/Jx0.sum() + psi;    
    return loss;
  
  # optimization loop    优化循环

  Time_epoch = 0#记录优化开始时间

  # for epoch in range(optParams['maxEpochs']):
  epoch = 0;
  while (volchange>0.01 or epoch < 30):#体积分数变化（即密度变化的幅度）
    print(epoch)
    start_epoch = time.time()
#优化器更新权重（核心训练步）
    opt_state = opt_update(epoch, \
                optimizers.clip_grads(jax.grad(computeLoss)(get_params(opt_state)), 0.2),\
                opt_state)

    density = topNet.forward(get_params(opt_state), xy);#前向传播（得到当前密度场）

    J, Jx = FE.objectiveHandle(density.reshape(-1));#有限元分析（目标函数计算）

    volf= jnp.mean(density);#当前结构的平均密度（即体积分数）

    volchange = jnp.amax(jnp.amax(jnp.abs(density.reshape((mesh['nelx'], mesh['nely'])).T- densityOld.reshape((mesh['nelx'], mesh['nely'])).T))); #本轮与上轮的密度变化幅度（判断是否收敛）
    densityOld =density;

    History_J[epoch,:] =[epoch, J, volf, volchange]

    if(epoch%10 == 0):
      status = 'epoch {:d}, J {:.10F}, vf {:.4F}, ch {:.4F}'.format(epoch, J, volf, volchange);
      print(status);

    epoch =epoch +1;

  print("\n\n*****Topology Optimization of minimum compliance*****\n\n");
  status = 'epoch {:d}, J {:.10F}, vf {:.4F}, ch {:.4F}'.format(epoch-1, J, volf, volchange);
  print(status);
  return density, get_params(opt_state), History_J

#  ~~~~~~~~~~~~ 前处理 ~~~~~~~~~~~~~#
nelx, nely = 60, 20;
res = 1 ;
elemSize = np.array([1., 1.])
mesh = {'ndim':2, 'nelx':nelx, 'nely':nely, 'elemSize':elemSize, 'ndof8':2*(nelx+1)*(nely+1), 'ndof4':(nelx+1)*(nely+1), 'numElems':nelx*nely, 'res': res};

# observe that xyElems is an array from jax. 注意到 xyElems 是 jax 中的一个数组。
# This makes tracking the variable possible  这使得追踪该变量成为可能
xyElems = jnp.array(generatePointsInsideDomain(mesh));
print(xyElems.size)

edofMat4x, edofMat4y, edofMat4, edofMat8, iK4x, jK4x , iK4y, jK4y , iK4, jK4 , iK8, jK8 = getMeshStructure(mesh);
B = getBMatrix(mesh, 0., 0.); # eval B matrix at elem center在单元中心处计算 B 矩阵

"""### Material"""

#Next we define the relevant material property. 接下来我们定义相关的材料属性。
# We are concerned only with structural mech我们只关注结构力学
# at the moment. penal here refers to the SIMP penalization constant目前，这里的 “penal” 指的是 SIMP 惩罚常数。
material = {'Emax':1., 'Emin':1e-3, 'nu':0.3, 'penal':3., 'k' : 1., 'alpha_th': 5e-4};

material['KEm'], material['KEth'], material['CEthm'] = getD0(material);

"""### BC"""

#  ~~~~~~~~~~~~ 约束条件定义 ~~~~~~~~~~~~~#
# Chose mechanical loading condition选择机械加载条件
# BothSide Fixed Beam 'ThermoMecha' [example = 1] 两端固定梁 “热机械”[示例 = 1]
### load orientation..... Single central and half at both quater [load_orien = 0], Single central load [load_orien = 1], distributed load [load_orien = 2]荷载方向..... 单个中心荷载和两端各四分之一处的半荷载 [load_orien = 0]，单个中心荷载 [load_orien = 1]，分布荷载 [load_orien = 2]
# Cantiliver Beam 'TipCantilever' [example = 0] 悬臂梁 “TipCantilever”[示例 = 0]

example = 1; # see below for description
load_orien = 0; #
#  ~~~~~~~~~~~~Other Simulation Parameters~~~~~~~~~~~~~#
Tref = 0 # Reference Temperature
Tsink = 0 # Sink Temperature
q = 3 # Heat flux 热通量

# BC's and support
force = 1
exampleName = ['TipCantilever', 'ThermoMecha'][int(example)];

if (exampleName == 'TipCantilever'):
  symXAxis = False;
  symYAxis = False;
elif (exampleName == 'ThermoMecha'):
  symXAxis = False;
  symYAxis = True;

topth, bottomth, leftth, rightth, alldofsth, freedofsth, fixeddofsth, alldofsm, freedofsm, fixeddofsm = BndrNode(exampleName);

bc = {'load_orien':load_orien,'exampleName':exampleName, 'force':force, 'topth':topth,'bottomth':bottomth,'leftth':leftth,'rightth':rightth, 'alldofsth':alldofsth,'fixeddofsth':fixeddofsth,'freedofsth':freedofsth, 'alldofsm':alldofsm,'fixeddofsm':fixeddofsm,'freedofsm':freedofsm,'symXAxis':symXAxis, 'symYAxis':symYAxis, 'Tref':Tref, 'Tsink':Tsink, 'q':q};

"""### Symmetry

The resulting structure might be symmetric about an axis. However, owing to the nonlinearity of the NN this may not be enforced implicitly. We therefore explicitly enforce symmetry by transforming the coordinates由此产生的结构可能关于某一轴对称。然而，由于神经网络的非线性特性，这种对称性可能不会被隐式地强制实现。因此，我们通过变换坐标来显式地强制对称性。

"""

# transform the coordinates of the elem centres based on if symm is enforced by the prob.根据问题是否强制要求对称性，转换单元中心的坐标。
xyElems = imposeSymmetry(xyElems, mesh, bc);

"""### FE Solver CM

We now turn our attention to defining functions that are needed for solving the system. We use jit to speed up the computation现在我们将注意力转向定义求解该系统所需的函数。我们使用 jit 来加快计算速度。

### Neural Network

# Opt

### Projections

Input and output projections help us define among many geometric, manufacturing constraints.输入和输出投影有助于我们在众多几何和制造约束中进行定义

### Optimization
Finally, we are now ready to express the optimization problem
"""

nnspec = {'outputDim':1, 'numNeuronsPerLayer':10,  'numLayers':5};

# Optimization params优化参数
lossMethod = {'type':'penalty', 'alpha0':0.05, 'delAlpha':0.05};
#lossMethod = {'type':'logBarrier', 't0':3, 'mu':1.1};

minRadiusFn = 3.5 # lambda x, y: 20. + 0.*x
maxRadiusFn = 50 # lambda x, y: 50. + 0.*x
fourierMap = {'isOn': True, 'minRadiusFn':minRadiusFn, \
              'maxRadiusFn':maxRadiusFn, 'numTerms':200};

fourierMap['map'] = computeFourierMap(mesh, fourierMap)


optimizationParams = {'maxEpochs':2501, 'learningRate':0.01, 'desiredVolumeFraction':0.4,\
                     'lossMethod':lossMethod}

"""# Run"""
start_opt = time.time()

density, nnwts, History_J = optimizeDesign(xyElems, optimizationParams, mesh, material, bc, fourierMap, nnspec)

print("Total Design Optimization Execution time: ", time.time()-start_opt, " s ... ... ...")

print("\n\n*****Final result of minimum compliance*****\n\n");
status = 'epoch {:.2F}, J {:.10F}, vf {:.4F}, ch {:.4F}'.format(History_J[(optimizationParams['maxEpochs']-1),0], History_J[(optimizationParams['maxEpochs']-1),1], History_J[(optimizationParams['maxEpochs']-1),2], History_J[(optimizationParams['maxEpochs']-1),3]);
print(status);
plt.figure(figsize=(6, 2), dpi=1000);#控制拓扑优化结果的最小和最大特征尺度
plt.imshow(-density.reshape((mesh['nelx'], mesh['nely'])).T,\
          cmap='gray')
plt.axis('off')
plt.savefig("Graph_final_MinCom.png", format="PNG",bbox_inches='tight')
plt.show();

topNet = TopNet(nnspec)
res = 5;#重采样倍率。把原来每个单元细分成 res×res 个采样点
xy = jnp.array(generatePointsInsideDomain(mesh, res));
xy = imposeSymmetry(xy, mesh, bc);#若设了对称性，就把采样点映射成对称域（与训练时一致）
if(fourierMap['isOn']):
  xy = applyFourierMap(xy, fourierMap)#若启用傅里叶投影，先把坐标投影到频域特征空间（保证长度尺度约束与训练一致）。
density_highres = topNet.forward(nnwts, xy);

print("\n\n*****High Resolution result of minimum compliance*****\n\n");
plt.figure(figsize=(6, 2), dpi=1000);
plt.imshow(-density_highres.reshape((mesh['nelx']*res, mesh['nely']*res)).T,\
          cmap='gray')#灰度显示拓扑
plt.axis('off')
plt.savefig("High_Resolution_result_Graph_final_MinCom.png", format="PNG",bbox_inches='tight')
plt.show();
#画收敛历史（柔度 + 体积分数）
plt.figure(figsize=(7.4,3.7));
host = host_subplot(111)
par1 = host.twinx()

host.set_xlim(0, (optimizationParams['maxEpochs']-1))
host.set_ylim(0, np.max(History_J[:,1])+30)
par1.set_ylim(0, 1.0)

host.set_xlabel("Epoch")
host.set_ylabel("Compliance")
par1.set_ylabel("Volume Fraction")

p1, = host.plot(History_J[:,0],History_J[:,1], label="Compliance")
p2, = par1.plot(History_J[:,0],History_J[:,2], label="Volume Fraction")

host.legend()

host.axis["left"].label.set_color(p1.get_color())
par1.axis["right"].label.set_color(p2.get_color())

plt.draw()
plt.savefig("Final_Comp_VS_Eposch.png", format="PNG")
plt.show()

print("Total Execution time: ", time.time()-start_x, " s ... ... ...")