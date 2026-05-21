import os
import google.generativeai as genai
from dotenv import load_dotenv
import streamlit as st
import datetime
import pandas as pd
import graphviz
import heapq
import requests
import json

load_dotenv()

@st.cache_data
def load_distance_data():
    #역 간 소요시간 데이터를 불러옵니다.
    file_name = "서울교통공사 역간거리 및 소요시간_240810.csv"
    try:
        return pd.read_csv(file_name, encoding='cp949') # 옛날 윈도우 방식의 한글 코드일 경우의 처리
    except:
        return pd.read_csv(file_name, encoding='utf-8')

def parse_time(time_str):
    #01:30 같은 시간 문자열을 1.5 같이 분 단위로 변환
    try:
        if pd.isna(time_str) or str(time_str).strip() == "":
            return 2.0 #기본값
        parts = str(time_str).split(':')
        minutes = int(parts[0])
        seconds = int(parts[1])
        return minutes + (seconds / 60.0)
    except:
        return 2.0 #파싱 실패해도 기본값 2.0

def build_subway_graph(df):
    #데이터를 읽어 그래프를 생성하고, 환승역까지 연결함
    graph = {}

    for i in range(len(df)-1):
        curr = df.iloc[i]
        next_step = df.iloc[i+1]

        # 같은 호선일 때만 연결
        if curr['호선'] == next_step['호선']:
            u = f"{curr['역명']}_{curr['호선']}"
            v = f"{next_step['역명']}_{next_step['호선']}"

            # 소요시간 = 현재역에서 다음역까지 걸리는 시간
            weight = parse_time(next_step['소요시간'])

            #그래프 만들기
            if u not in graph: graph[u] = {}
            if v not in graph: graph[v] = {}

            # 양방향 그래프
            graph[u][v] = weight
            graph[v][u] = weight

    # 역 이름 별로 그룹핑 ex. 서울역 -> ["서울역_1", "서울역_4"]
    station_groups = {}
    for node in graph.keys():
        station_name = node.split('_')[0]

        if station_name not in station_groups:
            station_groups[station_name] = []
        station_groups[station_name].append(node)

    transfer_penalty = 10.0  # 환승 소요 시간

    for name, nodes in station_groups.items():
        if len(nodes) > 1:
            for i in range(len(nodes)):
                for j in range(i+1, len(nodes)):
                    station_a = nodes[i]
                    station_b = nodes[j]

                    if station_b not in graph[station_a]:
                        graph[station_a][station_b] = transfer_penalty
                    
                    if station_a not in graph[station_b]:
                        graph[station_b][station_a] = transfer_penalty
                    
    return graph

# 혼잡도 데이터 처리 함수
@st.cache_data
def load_congestion_data():
    """
    [REST API] 서울교통공사 혼잡도 데이터 가져오기
    Returns: (DataFrame, status_msg) 튜플을 반환
    """
    base_url = "https://api.odcloud.kr/api/15071311/v1/uddi:daf4624e-d52d-4b09-856b-e1c13749b20e"
    service_key = os.getenv("DATA_GO_KR_KEY")
    
    # 기본 CSV 파일명
    csv_file = "서울교통공사_지하철혼잡도정보_20250930.csv"
    
    # 헬퍼 함수: CSV 읽기 (인코딩 처리)
    def load_csv():
        try:
            return pd.read_csv(csv_file, encoding='cp949')
        except:
            return pd.read_csv(csv_file, encoding='utf-8')

    if not service_key:
        return load_csv(), "no_key"

    try:
        # [첫 페이지 시험으로 요청]
        params = {
            "serviceKey": service_key,
            "page": 1,
            "perPage": 1, 
            "returnType": "JSON"
        }
        
        response = requests.get(base_url, params=params)
        
        if response.status_code != 200:
            print(f"🚨 API 실패({response.status_code}) -> CSV 사용")
            return load_csv(), "api_fail"
            
        data = response.json()
        total_count = data.get("totalCount", 2000)
        print(f"✅ API 연결 성공! 데이터 {total_count}개 요청 중...")

        # [해당 api 데이터 요청]
        params["perPage"] = total_count
        final_response = requests.get(base_url, params=params)
        final_data = final_response.json()
        
        if "data" in final_data:
            df = pd.DataFrame(final_data["data"])
            return df, "success" # 성공 시 데이터와 "success" 메시지 반환
        else:
            return load_csv(), "structure_error"

    except Exception as e:
        print(f"🚨 에러 발생: {e}")
        return load_csv(), "error"
    
            
    

def get_day_type(current_time):
    # 날짜를 입력받아 요일(평일/토요일/일요일) 구분을 함.
    weekday = current_time.weekday()
    if weekday < 5:
        return "평일"
    elif weekday == 5:
        return "토요일"
    else:
        return "일요일"

# 시간 열을 return
def get_congestion_col_name(current_time):
    # 규칙: 0~29분 -> 00분, 30~59분 -> 30분
    hour = current_time.hour
    minute = current_time.minute

    if hour == 0: hour = 24

    if minute < 30:
        return f"{hour}시00분"
    else:
        return f"{hour}시30분"

def get_congestion_value(df, station_name, line_number, time_col, day_type):
    line_str = str(line_number)

    # 1호선이 1로만 적혀있을 경우 1호선으로 바꿔준다.
    if "호선" not in line_str:
        line_str = f"{line_str}호선"    
    
    #출발역 열에서 station_name역만 체크/ 호선, 요일도 마찬가지
    condition = ((df['출발역'] == station_name) &  
                (df['호선'] == line_str) &
                (df['요일구분'] == day_type))

    rows = df[condition] #위 두 조건이 모두 체크된 줄만 남겨서 row라는 새 표에 담음

    if rows.empty:
        return 0

    if time_col not in df.columns:
        return 0

    try:
        max_congestion = rows[time_col].max() # rows[time_col] 뜻은 그 칸에 적힌 혼잡도 점수들을 다 내놓으라는 뜻이다.
        return float(max_congestion)
    except:
        return 0

def calculate_effective_cost(travel_time, congestion, is_transfer=False, weight_factor=1.5):
    """
    이동 비용 계산 함수 (교수님 피드백 반영 <- 각각을 정규화 안한다)
    - 환승: 혼잡도 패널티 없이 고정 시간만 소요된다 가정
    - 비용: 시간 * (1 + 혼잡도 패널티) <- 물리적 의미가 명확 '체감 시간'
    """

    if is_transfer:
        return travel_time

    # 34로 나누는 건 '값의 폭발 방지'를 위해 필수. 현재 지하철 좌석이 모두 꽉 차 있을 경우의 혼잡도가 34이므로.
    cong_ratio = congestion / 34.0 if congestion > 0 else 0.0

    # 가중치로 혼잡도 패널티 조정
    penalty = (cong_ratio ** 2) * weight_factor

    # 체감시간 계산
    effective_time = travel_time * (1.0 + penalty)   

    return effective_time

def find_optimal_path(graph, start_name, end_name, start_time, congestion_df, weight_factor=1.5):
    """
    다익스트라 알고리즘을 이용하여 최적 경로 탐색
    Returns: (총비용, 총시간, 경로리스트)
    """

    # 입력된 시작역과 도착역의 후보들 찾기 ex) 서울역 -> [서울역_1, 서울역_4]
    start_nodes = [node for node in graph if node.split('_')[0] == start_name]
    end_nodes = [node for node in graph if node.split('_')[0] == end_name]

    # 역을 찾을 수 없는 경우
    if not start_nodes or not end_nodes:
        return None, None, None

    queue = []

    # 요일은 출발 시점에서 고정 (자정 넘어가도 요일 특성은 유지된다고 가정)
    day_type = get_day_type(start_time)

    for start_node in start_nodes:
        # 맨 처음 queue에 들어갈 때는 (비용 0, 시간 0, 출발시각, 역이름, [경로])
        heapq.heappush(queue, (0.0, 0.0, start_time, start_node, [start_node]))

    visited = {}    # 방문한 역들의 각각 비용을 저장 {역이름 -> 최소비용}

    while queue:
        # 해당 역까지 오는 것의 비용, 전역부터 해당역까지 걸리는 시간, 현재 시간, 현재 역, 경로 
        current_cost, current_elapsed_time, current_time, current_node, path = heapq.heappop(queue)

        # 현재 역이 도착역과 같다면 종료
        if current_node.split('_')[0] == end_name:
            return current_cost, current_elapsed_time, path

        # 이미 더 적은 비용으로 방문한 적이 있다면 스킵
        if current_node in visited and visited[current_node] < current_cost:
            continue

        visited[current_node] = current_cost

        if current_node not in graph: continue

        # 인접 역 탐색
        for next_node, travel_time in graph[current_node].items():
            curr_name = current_node.split('_')[0]
            next_name = next_node.split('_')[0]
            is_transfer = (curr_name == next_name)

            congestion = 0 # 환승인 경우 열차 안에 있지 않기 때문에 혼잡도를 0으로 설정
            
            if not is_transfer:
                line_number = current_node.split('_')[1]

                col_name = get_congestion_col_name(current_time)    #시간 맞춰줌
                congestion = get_congestion_value(congestion_df, curr_name, line_number, col_name, day_type)

            step_cost = calculate_effective_cost(travel_time, congestion, is_transfer, weight_factor)
            new_cost = current_cost + step_cost

            new_elapsed_time = current_elapsed_time + travel_time
            new_time = current_time + datetime.timedelta(minutes=travel_time)

            if next_node not in visited or new_cost < visited[next_node]:
                heapq.heappush(queue, (new_cost, new_elapsed_time, new_time, next_node, path + [next_node]))
    return None, None, None


def create_route_graph(path, congestion_df, start_time):
    """
    찾아낸 경로(Path) 리스트를 받아 Graphviz 객체를 생성
    """

    graph = graphviz.Digraph()
    graph.attr(rankdir='TB')
    graph.attr(newrank='true')    
    graph.attr(nodesep='0.6', ranksep='0.5')
    graph.attr(splines='ortho') # 엣지를 직선이 아닌 부드러운 곡선으로

    current_time = start_time
    day_type = get_day_type(current_time)

    nodes_per_row=7
    
    # 경로를 7개의 덩어리(chunk)로 자르기
    chunks = [path[i:i + nodes_per_row] for i in range(0, len(path), nodes_per_row)]
    
    # 각 덩어리 별로 같은 줄에 배치
    for row_idx, chunk in enumerate(chunks):
        
        # 짝수 줄(0, 2...)은 정방향(LR), 홀수 줄(1, 3...)은 역방향(RL)
        is_reverse_row = (row_idx % 2 == 1)
        
        with graph.subgraph(name=f"cluster_row_{row_idx}") as c:
            c.attr(rank='same') 
            c.attr(pencolor='white') # 테두리 숨김
            
            # 노드 그리기
            for node_idx, current_node in enumerate(chunk):
                station_name, line_num = current_node.split('_')
                
                # 시간 및 혼잡도 계산 (약식)
                total_idx = row_idx * nodes_per_row + node_idx
                node_time = start_time + datetime.timedelta(minutes=total_idx * 2)
                col_name = get_congestion_col_name(node_time)
                congestion = get_congestion_value(congestion_df, station_name, line_num, col_name, day_type)
                
                fill_color = "lightgrey"
                if congestion >= 100: fill_color = "#ffcccc" # 지옥철
                elif congestion >= 34: fill_color = "#ffeeb0"# 34% 이상이면 자리 없음(서서 가야 함)
                else: fill_color = "#d9f2d0" # 앉아서 갈 수 있음
                
                label = f"{station_name}\n({line_num})"
                c.node(current_node, label=label, shape="box", style="filled", fillcolor=fill_color)
            
            # Graphviz는 엣지 방향대로 노드를 배치하므로, 
            # 역방향 줄은 노드들을 거꾸로 연결한 투명 선을 넣어줌            
            if len(chunk) > 1:
                if is_reverse_row:
                    # 역방향(RL): 뒤에서 앞으로 투명 선 연결 (예: E -> D -> C)
                    # 이렇게 해야 화면상에서 C가 D의 왼쪽에 놓임
                    for k in range(len(chunk)-1, 0, -1):
                        c.edge(chunk[k], chunk[k-1], style='invis', weight='10')
                else:
                    # 정방향(LR): 앞에서 뒤로 투명 선 연결 (예: A -> B -> C)
                    for k in range(len(chunk)-1):
                        c.edge(chunk[k], chunk[k+1], style='invis', weight='10')
    
    # 실제 보이는 선 연결하기
    for i in range(len(path) - 1):
        curr_node = path[i]
        next_node = path[i+1]
        
        # 몇 번째 줄인지 확인
        curr_row = i // nodes_per_row
        next_row = (i + 1) // nodes_per_row
        
        # 같은 줄 안에서의 이동인지 확인
        is_same_row = (curr_row == next_row)
        is_reverse_row = (curr_row % 2 == 1)

        curr_name = curr_node.split('_')[0]
        next_name_val = next_node.split('_')[0]
        is_transfer = (curr_name == next_name_val)

        edge_style = "dashed" if is_transfer else "solid"
        edge_label = "환승(10분)" if is_transfer else ""
        edge_color = "grey" if is_transfer else "black"
        
        # 엣지 그리기 옵션 설정
        if is_same_row:
            if is_reverse_row:
                # 역방향 줄에서는 실제 화살표(->)가 투명 뼈대(<-)와 반대임
                # 따라서 constraint='false'를 줘서 뼈대 배치를 망치지 않게 함
                graph.edge(curr_node, next_node, xlabel=edge_label, style=edge_style, color=edge_color, constraint='false')
            else:
                # 정방향 줄은 뼈대와 방향이 같으므로 그냥 그림
                graph.edge(curr_node, next_node, xlabel=edge_label, style=edge_style, color=edge_color)
        else:
            # 줄이 바뀔 때 (아래로 내려가는 화살표)
            # 오른쪽 끝에서 내려가거나, 왼쪽 끝에서 내려가거나 자동으로 됨
            graph.edge(curr_node, next_node, xlabel=edge_label, style=edge_style, color=edge_color)

    return graph
            

def create_route_summary(start, dest, total_time, avg_cong, path, df_congestion, start_time):
    """
    챗봇에게 넘겨줄 '경로 요약 보고서'를 만드는 함수 (Context 생성용)
    """
    summary = f"""
    [현재 분석된 경로 정보]
    1. 출발: {start} -> 도착: {dest}
    2. 총 소요시간: {int(total_time)}분
    3. 평균 혼잡도: {int(avg_cong)}%
    4. 출발 시각: {start_time.strftime('%H시 %M분')}
    
    [상세 경로 및 혼잡도]
    """
    
    # 경로상의 상세 정보를 텍스트로 풀어서 씁니다.
    temp_time = start_time
    day_type = get_day_type(temp_time)
    
    for i, node in enumerate(path):
        s_name, l_num = node.split('_')
        col_name = get_congestion_col_name(temp_time)
        val = get_congestion_value(df_congestion, s_name, l_num, col_name, day_type)
        
        status = "여유"
        if val >= 70: status = "매우 혼잡(지옥철)"
        elif val >= 34: status = "보통(서서 감)"
        
        summary += f"- {s_name}({l_num}호선): 혼잡도 {int(val)}% ({status})\n"
        temp_time += datetime.timedelta(minutes=1.5)
        
    summary += "\n위 정보를 바탕으로 사용자의 질문에 답변해 주세요."
    return summary
        



df_distance = load_distance_data()
subway_graph = build_subway_graph(df_distance)
df_congestion, load_status = load_congestion_data()
# count = 0

# if load_status == "success":
#     if(count == 0):
#         st.toast("🌐 공공데이터포털 API 연동 성공!", icon="✅")
#         count += 1    
if load_status == "api_fail":
    st.toast("API 호출 실패. 로컬 CSV 데이터를 사용합니다.", icon="⚠️")
elif load_status == "no_key":
    st.toast("API 키가 없습니다. 로컬 CSV 데이터를 사용합니다.", icon="ℹ️")

#1. 페이지 설정
st.set_page_config(page_title = "지하철 혼잡도 분석기", layout = "wide")

# 상태(Session State) 초기화
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False
if "messages" not in st.session_state:
    st.session_state.messages = []

# 분석한 결과를 저장할 변수 초기화
if "start_station" not in st.session_state:
    st.session_state.start_station = ""
if "destination_station" not in st.session_state:
    st.session_state.destination_station = ""
if "select_time" not in st.session_state:
    st.session_state.select_time = datetime.datetime.now()
if "weight_factor" not in st.session_state:
    st.session_state.weight_factor = 1.5

# 사이드바
with st.sidebar:
    st.header("⚙️ 설정")
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    if not gemini_api_key:
        st.error("⛔ .env 파일에서 키를 찾을 수 없습니다.")

    st.write("분석할 역과 시간을 설정하세요")

    with st.form(key="analysis_form"):
        start_input = st.text_input("출발역 입력", placeholder="예: 잠실") #출발역 입력
        destination_input = st.text_input("도착역 입력", placeholder="예: 강남") #도착역 입력
        time_input = st.time_input("시간 선택", value = st.session_state.select_time) #시간 선택

        st.markdown("---")

        submit_button = st.form_submit_button(label="분석 시작")
    
    if submit_button:
        if start_input and destination_input:
            st.session_state.analyzed = True
            st.session_state.start_station = start_input
            st.session_state.destination_station = destination_input
            st.session_state.select_time = time_input
            st.session_state.last_path_id = None # 분석을 새로 하면 대화 기록 리셋
            st.session_state.messages = []
        else:
            st.warning("출발역 이름을 입력해주세요!")
    
    # 분석이 된 상태라면 가중치 조절 슬라이더 표시
    if st.session_state.analyzed:
        st.markdown("---")
        st.write("### ⚖️ 가중치 조절 (실시간)")
        
        # 슬라이더 생성
        # key="weight_factor"로 설정하면, 값을 바꿀 때마다 
        # st.session_state.weight_factor 값이 자동으로 바뀌고 화면이 다시 실행됩니다.
        st.slider(
            "혼잡도 민감도 (0.0 ~ 5.0)",
            min_value=0.0,
            max_value=5.0,
            step=0.1,
            key="weight_factor",
            help="값이 클수록 혼잡한 경로를 더 강하게 피합니다."
        )

# 메인 화면
st.title("🚇 혼잡도가 제일 낮은 지하철 노선 추천")

# 분석 시작을 눌렀을 때
if st.session_state.analyzed:
    start_station = st.session_state.start_station
    destination_station = st.session_state.destination_station
    now = datetime.datetime.now() # 오늘 날짜를 기준으로 계산하도록
    time_only = st.session_state.select_time # 사용자가 입력한 시간
    selected_time = datetime.datetime.combine(now.date(), time_only) # 오늘 날짜 + 사용자가 입력한 시간    

    # 다익스트라 알고리즘 실행중
    with st.spinner(f"'{start_station}'에서 '{destination_station}'까지 최적 경로를 분석 중입니다..."):
        # 추천 경로 계산 (혼잡도 가중치 기준)
        cost, elapsed_time, path = find_optimal_path(
            subway_graph, start_station, destination_station, selected_time, df_congestion,
            weight_factor = st.session_state.weight_factor # 이 코드로 변경된 가중치 값 적용
        )

        # 단순히 제일 빠른 경로 (혼잡도 고려 안 함)
        _, time_fast, _ = find_optimal_path(
            subway_graph, start_station, destination_station, selected_time, df_congestion, weight_factor=0.0
        )
        
    
    # 결과가 있을 경우 시각화
    if path:   
        broken_node = None
        total_congestion = 0 
        check_count = 0

        temp_time = selected_time
        day_type = get_day_type(temp_time)
        valid_path = path # 잘라낸 경로 저장할 변수 초기화

        for i,node in enumerate(path):
            # 1. 막차 시간 체크 (Time Check) ⏰
            curr_h = temp_time.hour
            curr_m = temp_time.minute
            
            is_cutoff = False
            
            # (1) 평일 기준: 00시 30분 이후 ~ 04시 이전이면 끊김
            if day_type == "평일":
                if (curr_h == 0 and curr_m >= 30) or (1 <= curr_h < 5):
                    is_cutoff = True
            
            # (2) 주말(토/일) 기준: 00시 00분 이후 ~ 04시 이전이면 끊김
            else:
                if (curr_h == 0) or (1 <= curr_h < 5):
                    is_cutoff = True
            
            if is_cutoff:
                s_name, l_num = node.split('_')
                broken_node = f"{s_name}({l_num}호선)"
                valid_path = path[:i+1] # 끊긴 역까지의 경로
                break # 더 계산하지 않고 루프 탈출

            s_name, l_num = node.split('_')
            col_name = get_congestion_col_name(temp_time)
            
            # 혼잡도 조회
            val = get_congestion_value(df_congestion, s_name, l_num, col_name, day_type)          
            
            total_congestion += val
            check_count += 1
            temp_time += datetime.timedelta(minutes=1.5) # 역마다 2분 흐름 가정 이건 나중에 실제 데이터를 가져오도록 수정
    
        if broken_node:
            cutoff_time_msg = "00시 30분" if day_type == "평일" else "00시 00분"

            st.error(f"⛔ **운행 종료 감지!**")
            st.warning(f"선택하신 경로로 이동 시, **{broken_node}** 부근에서 열차 운행이 종료되어 더 이상 이동할 수 없습니다.")
            st.warning(f"현재 설정된 기준({day_type} {cutoff_time_msg} 이후)에 따라 운행이 종료된 것으로 판단됩니다.")
            st.info("💡 심야 버스를 이용하거나, 더 이른 시간에 출발해주세요.")
            
            # 끊긴 경로라도 시각화해서 보여줌
            st.caption(f"참고: {broken_node} 도착 전까지의 경로")
            path_graph = create_route_graph(valid_path, df_congestion, selected_time)
            st.graphviz_chart(path_graph, use_container_width=True)
        else:
            st.success(f"✅ 경로 탐색 성공! ({start_station} ➔ {destination_station})")

            # --섹션 2: 시각화 부분--
            st.subheader("🗺️ 추천 경로 시각화")
            path_graph = create_route_graph(path, df_congestion, selected_time)
            st.graphviz_chart(path_graph, use_container_width=True)

            st.caption("※ 🟢초록: 앉을 수 있음 (여유) / 🟡노랑: 서서 가야 함 (보통) / 🔴빨강: 매우 혼잡")

            st.divider()

            # --섹션3: 추천경로와 최단경로의 비교
            # 도착 예정 시간 계산
            arrival_time = selected_time + datetime.timedelta(minutes=elapsed_time)
            # 시간 차이 계산
            time_diff = int(elapsed_time - time_fast)
            # 평균 혼잡도
            avg_congestion = total_congestion / check_count if check_count > 0 else 0

            st.write(f"**1. 추천 경로 시간 (`elapsed_time`):** {elapsed_time}")
            st.write(f"**2. 최단 경로 시간 (`time_fast`):** {time_fast}")

            # 3단 정보 표시 (도착시간, 시간차이, 평균혼잡도)
            col1, col2, col3 = st.columns(3)
            
            col1.metric("🏁 도착 예정 시각", arrival_time.strftime("%H시 %M분"))
            col1.caption(f"총 {int(elapsed_time)}분 소요")
            
            col2.metric("⏱️ 최단 경로와 비교", f"+{time_diff}분")
            if time_diff <= 2:
                col2.caption("최단 경로와 거의 차이가 없습니다!")
            else:
                col2.caption(f"최단 경로보다 {time_diff}분 더 걸리지만 쾌적합니다.")
                
            col3.metric("📊 평균 혼잡도", f"{int(avg_congestion)}%")
            col3.caption(f"거쳐가는 역: {len(path)}개")

            st.divider()    

            # --섹션4: Gemini ai 챗봇 기능

            st.subheader("💬 지하철 AI 비서와 대화하기")

            # 대화 기록 초기화 로직 (새로운 경로 분석 시 리셋)
            current_path_id = f"{start_station}-{destination_station}-{selected_time}-{st.session_state.weight_factor}"
            
            # 경로가 바뀌었거나 처음 실행이면 초기화
            if "chat_history" not in st.session_state or st.session_state.get("last_path_id") != current_path_id:
                st.session_state.last_path_id = current_path_id
                st.session_state.chat_history = []
                
                # Gemini에게 줄 '경로 요약본(Context)' 생성
                context_summary = create_route_summary(
                    start_station, destination_station, elapsed_time, 
                    avg_congestion, path, df_congestion, selected_time
                )
                st.session_state.route_context = context_summary
                
                # 첫 인사말
                st.session_state.chat_history.append({
                    "role": "model",
                    "content": f"안녕하세요! **{start_station}**에서 **{destination_station}**까지 가는 경로를 분석해 드렸습니다. 궁금한 점이 있으신가요? (예: 제일 혼잡한 역은 어디야?)"
                })

            # 채팅 히스토리 출력
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            # 사용자 입력 처리
            if prompt := st.chat_input("이 경로에 대해 물어보세요..."):
                if not gemini_api_key:
                    st.error("⚠️ .env 파일에 API Key가 없습니다.")
                else:
                    # 사용자 메시지 표시
                    st.chat_message("user").write(prompt)
                    st.session_state.chat_history.append({"role": "user", "content": prompt})

                    with st.spinner("AI가 답변 중입니다..."):
                        try:
                            genai.configure(api_key=gemini_api_key)
                            model = genai.GenerativeModel('gemini-2.5-flash')
                            
                            # [핵심] Context + History + Query 결합하여 전송
                            full_prompt = f"""
                            당신은 친절한 지하철 길찾기 도우미입니다. 아래 정보를 바탕으로 답변하세요.
                            
                            {st.session_state.route_context}
                            
                            [대화 내역]
                            {st.session_state.chat_history[:-1]} 
                            
                            [사용자 질문]
                            {prompt}
                            """
                            
                            response = model.generate_content(full_prompt)
                            ai_reply = response.text
                            
                            # AI 응답 표시
                            with st.chat_message("model"):
                                st.markdown(ai_reply)
                            st.session_state.chat_history.append({"role": "model", "content": ai_reply})
                            
                        except Exception as e:
                            st.error(f"에러 발생: {e}")
    else:
        # 경로를 못 찾았을 때
        st.error(f"🚨 경로를 찾을 수 없습니다.")
        st.warning("1. 출발역/도착역 이름이 정확한지 확인해주세요. (예: '서울역', '강남')")
        st.warning("2. 현재 데이터는 1~8호선 역만 포함하고 있습니다.")
        st.warning("3. 서로 연결되지 않은 구간일 수 있습니다.")



else:
    st.markdown("""
    👋 환영합니다!
    왼쪽 사이드바에서 출발역, 도착역, 시간을 설정하고
    **[분석 시작]** 버튼을 눌러주세요.

    주의 !

    -서울역을 제외한 역들은 역이름만 적어주세요. (예: 강남역 ❌ -> **강남** ⭕)
    
    -현재 서울에 위치한 1~8호선 역들만 분석 가능합니다.    
    """)


#테스트용 코드
# with st.expander("개발자용: 그래프 데이터 확인하기 (클릭)"):
#     st.write(f"총 로드된 역(node) 개수: {len(subway_graph)}개")

#     test_station = "서울역_1"
#     if test_station in subway_graph:
#         st.write(f"{test_station}과 연결된 역 정보:")
#         st.json(subway_graph[test_station])
#     else:
#         st.error(f"'{test_station}' 데이터가 그래프에 없습니다. 이름 형식을 확인하세요.")

#     st.write("전체 그래프 구조 일부:")
#     st.write(dict(list(subway_graph.items())[:3]))

#     st.divider()
#     st.write("요일별 혼잡도 데이터 매핑 테스트")

#     now = datetime.datetime.now()
#     day_type = get_day_type(now)
#     col_name = get_congestion_col_name(now)

#     val = get_congestion_value(df_congestion, "서울역", "1", "19시00분", day_type)

#     st.write(f"오늘은 {day_type}입니다. ")
#     st.write(f"현재 시간 기준 칼럼: {col_name}")
#     st.write(f"서울역(1호선)의 예측 혼잡도(Max): {val}")

#     fake_day = "일요일"
#     val_sunday = get_congestion_value(df_congestion, "서울역", "1", "19시00분", fake_day)
#     st.write(f"만약 일요일이라면 {val_sunday}")

#     st.divider()
#     st.write(" **다익스트라 알고리즘 테스트** ")

#     start_test = "신당"
#     end_test = "서울역"
#     time_test = datetime.datetime.now()

#     cost, elapsed, path = find_optimal_path(subway_graph, start_test, end_test, time_test, df_congestion)

#     if path:
#         st.success(f"🎉 경로 찾기 성공! ({start_test} -> {end_test})")
#         st.write(f"⏱️ 총 소요 시간: **{elapsed}분**")
#         st.write(f"📍 경로: {' ➔ '.join(path)}")
#     else:
#         st.error("경로를 찾을 수 없습니다. (연결 끊김 확인 필요)")



