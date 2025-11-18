import numpy as np  # 做题先写 "解"
import pickle  # 用于保存和加载智能体
import os  # 用于文件操作

# 因为我们之后需要创建两个 Agent 互相下棋，所以定义一个 Agent 的类会方便一点
class Agent():

    # 初始化，不复杂，参数只有仨
    def __init__(self,OOXX_Index,Epsilon,Alpha):
        self.index = OOXX_Index # OOXX_Index 用 1 或者 2 代表是两个 Agent 当中的哪一个
        self.epsilon = Epsilon # Epsilon 就是 ε-Greedy 策略中的随机选择概率
        self.alpha = Alpha # Alpha 就是学习率
        self.value = np.zeros((3,3,3,3,3,3,3,3,3)) # 储存状态价值的表
        # OOXX的棋盘一共有 9 个位置，每个位置有 3 种情况（O、X、无）
        # 所以我们用一个 9 维的向量来表示状态，每个维度表示一个位置上的 3 种情况
        # 想像一下我们用一个 361 维向量来表示围棋的状态，这个向量会非常巨大
        # 在实际上不可行，所以对于状态空间非常大的情况我们需要别的表示状态的方法
        # 例如使用深度神经网络 （具体可以参考我讲解 AlphaGo 的视频 https://www.bilibili.com/video/BV1hb4y197he）
        self.stored_Outcome = np.zeros(9).astype(np.int8) # Agent 内部记录的后果，初始化为 0，表示空棋盘
        # 因为我们要将后果作为价值矩阵的索引，所以用 .astype(np.int8) 规定为整数

    # 重置状态
    def reset(self):
        self.stored_Outcome = np.zeros(9).astype(np.int8)

    # 输入为状态，输出为后果，同时进行价值更新（用于训练）
    def move(self,State):
        Outcome = State.copy() # 拷贝一份状态
        # 因为这个状态 State 对另一名玩家来说是后果
        # 需要留着用来学习价值，所以不能直接更改，因此 .copy() 拷贝一份
        available = np.where(Outcome==0)[0] # 先判断棋盘上有哪些地方可以落子，也就是 Outcome==0 的地方
        if np.random.binomial(1,self.epsilon): # 判断要不要采取 ε-Greedy 的随机行动
            Outcome[np.random.choice(available)] = self.index # 随机选择一个位置标注为 1 或着 2 （取决于是 Agent1 还是 Agent2）
        else: # 如果不随机，就采用最优策略
            temp_Value = np.zeros(len(available)) # 创建一个临时的价值向量
            for i in range(len(available)): # 对每一个可能落子的地方
                temp_Outcome = Outcome.copy() # 拷贝当前时刻的状态
                temp_Outcome[available[i]] = self.index # 假设在一个地方落子，得到后果
                temp_Value[i] = self.value[tuple(temp_Outcome)] # 调用价值函数，计算得到的后果的价值
            choose = np.argmax(temp_Value) # 选择价值最大的那一个行动
            Outcome[available[choose]] = self.index # 把选择的那个位置标注为 1 或着 2 （取决于是 Agent1 还是 Agent2）
        # 基于误差的学习法，或者说就是时序差分法 （在这个例子中即时奖励为 0）
        Error = self.value[tuple(Outcome)] - self.value[tuple(self.stored_Outcome)]
        #计算当前的后果的价值估计和储存的（上一个）后果的价值估计的误差
        self.value[tuple(self.stored_Outcome)] += self.alpha*Error # 更新储存的（上一个）后果的价值估计
        self.stored_Outcome = Outcome.copy() # 把当前的后果储存（因为接着就要进行下一步了）
        return Outcome # 返回当前的后果

    # 用于预测的最佳行动（不进行学习，用于与用户交互）
    def predict_move(self, State):
        Outcome = State.copy()
        available = np.where(Outcome==0)[0]
        if len(available) == 0:
            return Outcome
        temp_Value = np.zeros(len(available))
        for i in range(len(available)):
            temp_Outcome = Outcome.copy()
            temp_Outcome[available[i]] = self.index
            temp_Value[i] = self.value[tuple(temp_Outcome)]
        choose = np.argmax(temp_Value)
        Outcome[available[choose]] = self.index
        return Outcome

    # 保存智能体
    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self.value, f)
        print(f"智能体已保存到 {filename}")

    # 加载智能体
    def load(self, filename):
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                self.value = pickle.load(f)
            print(f"智能体已从 {filename} 加载")
            return True
        else:
            print(f"文件 {filename} 不存在")
            return False

# 写一个函数判断输赢
# 这里我们直接用暴力枚举判断输赢就行了，因为状态空间就这么简单
def Judge(Outcome,OOXX_Index): # 输入为状态和对应的玩家
    Triple = np.repeat(OOXX_Index,3)
    winner = 0  # 默认胜负未分
    if 0 not in Outcome: # 没地方下了
        winner = 3 # 平局
    if (Outcome[0:3]==Triple).all() or (Outcome[3:6]==Triple).all() or (Outcome[6:9]==Triple).all(): # 分别判断三行
        winner = OOXX_Index
    if (Outcome[0:7:3]==Triple).all() or (Outcome[1:8:3]==Triple).all() or (Outcome[2:9:3]==Triple).all(): # 分别判断三列
        winner = OOXX_Index
    if (Outcome[0:9:4]==Triple).all() or (Outcome[2:7:2]==Triple).all(): # 分别判断两条对角线
        winner = OOXX_Index
    return winner # 返回玩家是否胜利

# 显示棋盘
def display_board(State):
    """显示棋盘，0表示空，1表示O，2表示X"""
    symbols = {0: ' ', 1: 'O', 2: 'X'}
    print("\n   0   1   2")
    print("  ┌───┬───┬───┐")
    for i in range(3):
        print(f"{i} │ {symbols[State[i*3]]} │ {symbols[State[i*3+1]]} │ {symbols[State[i*3+2]]} │")
        if i < 2:
            print("  ├───┼───┼───┤")
    print("  └───┴───┴───┘")
    print("\n位置编号:")
    print("  0  1  2")
    print("  3  4  5")
    print("  6  7  8\n")

# 交互式游戏函数
def play_game(agent, user_first=True):
    """与智能体进行交互式游戏
    agent: 训练好的智能体
    user_first: True表示用户先手，False表示智能体先手
    """
    State = np.zeros(9).astype(np.int8)
    winner = 0
    user_symbol = 1 if user_first else 2
    agent_symbol = 2 if user_first else 1
    
    print("=" * 40)
    print("欢迎来到井字棋游戏！")
    print(f"您将使用 {'O' if user_symbol == 1 else 'X'}")
    print(f"智能体将使用 {'O' if agent_symbol == 1 else 'X'}")
    print("=" * 40)
    
    if not user_first:
        print("\n智能体先手...")
        State = agent.predict_move(State)
        display_board(State)
    
    while winner == 0:
        # 用户回合
        available = np.where(State==0)[0]
        if len(available) == 0:
            break
            
        print(f"\n可用的位置: {list(available)}")
        try:
            pos = int(input("请输入您要下的位置 (0-8): "))
            if pos not in available:
                print("该位置已被占用或无效，请重新输入！")
                continue
            State[pos] = user_symbol
        except ValueError:
            print("请输入有效的数字！")
            continue
        except KeyboardInterrupt:
            print("\n游戏已退出")
            return
        
        display_board(State)
        winner = Judge(State, user_symbol)
        if winner != 0:
            break
        
        # 智能体回合
        available = np.where(State==0)[0]
        if len(available) == 0:
            break
            
        print("\n智能体正在思考...")
        State = agent.predict_move(State)
        display_board(State)
        winner = Judge(State, agent_symbol)
    
    # 显示结果
    print("\n" + "=" * 40)
    if winner == user_symbol:
        print("恭喜！您赢了！")
    elif winner == agent_symbol:
        print("智能体赢了！")
    else:
        print("平局！")
    print("=" * 40)

# 训练函数
def train_agents():
    """训练两个智能体"""
    print("开始训练智能体...")
    Agent1 = Agent(OOXX_Index = 1, Epsilon=0.1, Alpha=0.1)
    Agent2 = Agent(OOXX_Index = 2, Epsilon=0.1, Alpha=0.1)
    
    Trial = 30000 # 训练 3 万次
    Winner = np.zeros(Trial) # 记录结果
    
    for i in range(Trial):
        if i % 5000 == 0:
            print(f"训练进度: {i}/{Trial} ({i*100//Trial}%)")
        if i==20000:  # 在 2 万次之后取消掉随机性
            Agent1.epsilon = 0
            Agent2.epsilon = 0
        Agent1.reset() # 重置状态
        Agent2.reset() # 重置状态
        winner = 0 # 默认胜负未分
        State = np.zeros(9).astype(np.int8) # 初始化棋盘
        # 我们默认 Agent1 先行
        # 并且以 Agent1 的视角定义 State 和 Outcome
        while winner == 0: #如果胜负未分
            Outcome = Agent1.move(State) # Agent1 采取行动，并且更新价值
            winner = Judge(Outcome,1) # 判断 Agent1 是否获胜
            if winner == 1: # 如果 Agent1 获胜
                Agent1.value[tuple(Outcome)] = 1 # Outcome 的价值对 Agent1 来说为 1
                Agent2.value[tuple(State)] = -1 # Agent2 对应的后果，也就是 Agent1 面临的 State 的价值对 Agent2 来说为 -1
            elif winner == 0: #如果胜负未分
                State = Agent2.move(Outcome) # Agent2 采取行动，并且更新价值
                winner = Judge(State,2) # 判断 Agent2 是否获胜
                if winner == 2: # 如果 Agent2 获胜
                    Agent2.value[tuple(State)]=1  # Agent2 对应的后果，也就是 Agent1 面临的 State 的价值对 Agent2 来说为 1
                    Agent1.value[tuple(Outcome)]=-1 # Outcome 的价值对 Agent1 来说为 -1
        Winner[i] = winner # 记录结果
    
    print("训练完成！")
    
    # 保存训练好的智能体
    Agent1.save("agent1_trained.pkl")
    Agent2.save("agent2_trained.pkl")
    
    # 可选：绘制训练曲线
    import matplotlib.pyplot as plt
    step = 250 # 每隔250局游戏计算一次胜率
    duration = 500 # 胜率根据前后共500局来计算
    def Rate(Winner):
        Rate1 = np.zeros(int((Trial-duration)/step)+1) # Agent1 胜率
        Rate2 = np.zeros(int((Trial-duration)/step)+1) # Agent2 胜率
        Rate3 = np.zeros(int((Trial-duration)/step)+1) # 平局概率
        for i in range(len(Rate1)):
            Rate1[i] = np.sum(Winner[step*i:duration+step*i]==1)/duration
            Rate2[i] = np.sum(Winner[step*i:duration+step*i]==2)/duration
            Rate3[i] = np.sum(Winner[step*i:duration+step*i]==3)/duration
        return Rate1,Rate2,Rate3
    
    Rate1,Rate2,Rate3=Rate(Winner)
    
    fig,ax=plt.subplots(figsize=(16,9))
    plt.plot(Rate1,linewidth=4,marker='.',markersize=20,color="#0071B7",label="Agent1")
    plt.plot(Rate2,linewidth=4,marker='.',markersize=20,color="#DB2C2C",label="Agent2")
    plt.plot(Rate3,linewidth=4,marker='.',markersize=20,color="#FAB70D",label="Draw")
    plt.xticks(np.arange(0,121,40),np.arange(0,31+1,10),fontsize=30)
    plt.yticks(np.arange(0,1.1,0.2),np.round(np.arange(0,1.1,0.2),2),fontsize=30)
    plt.xlabel("Trials(x1k)",fontsize=30)
    plt.ylabel("Winning Rate",fontsize=30)
    plt.legend(loc="best",fontsize=25)
    plt.tick_params(width=4,length=10)
    ax.spines[:].set_linewidth(4)
    plt.savefig("training_curve.png")
    print("训练曲线已保存为 training_curve.png")
    
    return Agent1, Agent2

# 主程序
if __name__ == "__main__":
    print("=" * 50)
    print("井字棋智能体系统")
    print("=" * 50)
    print("\n请选择操作：")
    print("1. 训练新的智能体")
    print("2. 加载已训练的智能体并开始游戏")
    print("3. 退出")
    
    while True:
        try:
            choice = input("\n请输入选项 (1/2/3): ").strip()
            
            if choice == "1":
                # 训练智能体
                Agent1, Agent2 = train_agents()
                print("\n训练完成！现在可以使用智能体进行游戏了。")
                # 询问是否立即开始游戏
                play_now = input("是否立即开始游戏？(y/n): ").strip().lower()
                if play_now == 'y':
                    agent_choice = input("选择智能体 (1 或 2): ").strip()
                    agent = Agent1 if agent_choice == "1" else Agent2
                    first_choice = input("您想先手吗？(y/n): ").strip().lower()
                    user_first = (first_choice == 'y')
                    play_game(agent, user_first)
            
            elif choice == "2":
                # 加载智能体并开始游戏
                agent_file = input("请输入智能体文件名 (默认: agent1_trained.pkl): ").strip()
                if not agent_file:
                    agent_file = "agent1_trained.pkl"
                
                # 确定智能体的索引（从文件名推断，或询问用户）
                agent_index = 1
                if "2" in agent_file:
                    agent_index = 2
                
                agent = Agent(OOXX_Index=agent_index, Epsilon=0, Alpha=0.1)
                if agent.load(agent_file):
                    first_choice = input("您想先手吗？(y/n): ").strip().lower()
                    user_first = (first_choice == 'y')
                    
                    # 可以多次游戏
                    while True:
                        play_game(agent, user_first)
                        again = input("\n是否再玩一局？(y/n): ").strip().lower()
                        if again != 'y':
                            break
                else:
                    print("无法加载智能体，请先训练智能体。")
            
            elif choice == "3":
                print("再见！")
                break
            
            else:
                print("无效选项，请输入 1、2 或 3")
        
        except KeyboardInterrupt:
            print("\n\n程序已退出")
            break
        except Exception as e:
            print(f"发生错误: {e}")
            import traceback
            traceback.print_exc()