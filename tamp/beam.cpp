#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <queue>
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
using Mask = uint64_t;
constexpr Mask bit(int slot) {
  return Mask{1} << slot;
}

struct State {
  Mask world;
  double score;
  double priority;
  int parent, pick, place;
};

struct Choice {
  double cost;
  int index;
};

template <int N>
struct Best {
  std::array<Choice, N> entries{};
  int size = 0;

  const Choice* begin() const { return entries.data(); }
  const Choice* end() const { return begin() + size; }

  void add(double cost, int index) {
    if (size == N && cost >= entries[N - 1].cost)
      return;
    int i = std::min(size, N - 1);
    while (i && cost < entries[i - 1].cost) {
      entries[i] = entries[i - 1];
      --i;
    }
    entries[i] = {cost, index};
    size = std::min(N, size + 1);
  }
};

double distance(const double* a, const double* b) {
  double sum = 0;
  for (int i = 0; i < 7; ++i) {
    double d = a[i] - b[i];
    sum += d * d;
  }
  return std::sqrt(sum);
}

struct Access {
  std::vector<std::pair<Mask, Mask>> groups;

  void merge() {
    // Grasps with the same persistent blockers become available together.
    std::sort(groups.begin(), groups.end());
    size_t n = 0;
    for (auto [mask, slots] : groups) {
      if (n && groups[n - 1].first == mask)
        groups[n - 1].second |= slots;
      else
        groups[n++] = {mask, slots};
    }
    groups.resize(n);
  }

  Mask available(Mask world) const {
    Mask slots = 0;
    for (auto [mask, targets] : groups)
      if (!(mask & world))
        slots |= targets;
    return slots;
  }
};

struct Placement {
  Mask invalidating;
  int index;
  double penalty;
};

struct Search {
  int num_grasps;
  const int64_t* slot;
  const double* q;
  const Mask* blocks;
  int goal;
  Mask required;
  const double* home;
  const double* dest;
  std::string_view scene;
  int width;

  const bool multi = scene == "multi";
  const bool dense = scene == "dense";
  std::array<std::vector<int>, 63> grasps{};
  std::vector<double> local = std::vector<double>(num_grasps);
  std::vector<Placement> places{};
  std::vector<std::vector<double>> transfers{size_t(num_grasps)};
  Access pickups{}, parking{};

  const double* approach(int i) const { return q + 21 * i; }
  const double* lift(int i) const { return approach(i) + 14; }

  int solve(int64_t* sequences, double* scores, int& columns) {
    Mask initial = bit(goal + 1) - 1;
    if (!prepare(initial))
      return 0;
    std::vector<std::vector<State>> history;
    history.push_back({{initial, 0, 0, -1, -1, -1}});
    for (int depth = 0; depth <= goal; ++depth) {
      const auto& beam = history.back();
      int count = 0;
      columns = depth * 2 + 1;
      for (const auto& state : beam) {
        auto target = best_picks<1>(state, goal);
        if (!target.size)
          continue;
        auto* row = sequences + count * columns;
        row[columns - 1] = target.entries[0].index;
        scores[count++] = target.entries[0].cost;
        const State* cursor = &state;
        for (int j = depth; j > 0; --j) {
          row[2 * j - 2] = cursor->pick;
          row[2 * j - 1] = cursor->place;
          cursor = &history[j - 1][cursor->parent];
        }
      }
      if (count || places.empty())
        return count;
      auto next = expand(beam);
      prune(next, depth);
      if (next.empty())
        return 0;
      history.push_back(std::move(next));
    }
    return 0;
  }

  bool prepare(Mask initial) {
    Mask fixed = (initial ^ required) | bit(goal);
    bool before_parking = true;
    for (int i = 0; i < num_grasps; ++i) {
      int s = slot[i];
      if (s > goal)
        before_parking = false;
      if (blocks[i] & fixed)
        continue;
      if (s > goal) {
        Mask occupied = blocks[i] | bit(s);
        parking.groups.emplace_back(occupied & ~initial, bit(s));
        const double* xy = dest + 2 * (s - goal - 1);
        double penalty =
            multi ? 0.0
                  : (0.86 - xy[0]) * (dense ? 4.2 : 1.3) +
                        (0.45 - std::abs(xy[1])) * (dense ? 7.5 : 2.5);
        places.push_back({occupied, i, penalty});
      } else {
        // Only the standard yaw samples count toward future access.
        if (before_parking)
          pickups.groups.emplace_back(blocks[i] & ~initial, bit(s));
        if (!(required & bit(s)))
          continue;
        grasps[s].push_back(i);
      }
      const double* grasp = approach(i) + 7;
      local[i] = distance(approach(i), grasp) + distance(grasp, lift(i));
    }
    for (Mask todo = required; todo; todo &= todo - 1) {
      int s = std::countr_zero(todo);
      if (grasps[s].empty())
        return false;
      if (multi)
        continue;
      // Never park where every grasp of a remaining object would fail.
      Mask common = ~Mask{0};
      for (int i : grasps[s])
        common &= blocks[i];
      for (auto& place : places)
        if (common & bit(slot[place.index]))
          place.invalidating |= bit(s);
    }
    std::erase_if(places, [&](const Placement& place) {
      return place.invalidating & fixed;
    });
    pickups.merge();
    parking.merge();
    return true;
  }

  template <int N>
  Best<N> best_picks(const State& state, int s) const {
    const double* from = state.place < 0 ? home : approach(state.place);
    Best<N> best;
    for (int i : grasps[s]) {
      if (blocks[i] & state.world)
        continue;
      double d = distance(from, approach(i));
      // Preserve the accumulation order of the original float64 scores.
      best.add(
          s == goal ? d + local[i] + state.score : state.score + d + local[i],
          i);
    }
    return best;
  }

  const std::vector<double>& carrying(int pick) {
    auto& costs = transfers[pick];
    if (costs.empty()) {
      costs.reserve(places.size());
      for (const auto& place : places) {
        double d = distance(lift(pick), lift(place.index));
        if (!multi)
          d += 0.95 * d + 2.4 * std::max(0., d - 1.8);
        costs.push_back(d + local[place.index]);
      }
    }
    return costs;
  }

  std::vector<State> expand(const std::vector<State>& beam) {
    std::vector<State> next;
    // A held world and a destination identify a unique successor and last slot.
    std::unordered_map<Mask, std::array<int, 63>> seen;
    std::vector<int> available(places.size());
    for (int parent = 0; parent < int(beam.size()); ++parent) {
      const auto& state = beam[parent];
      Mask remaining = state.world & required & ~bit(goal);
      for (; remaining; remaining &= remaining - 1) {
        int s = std::countr_zero(remaining);
        auto picks = best_picks<4>(state, s);
        if (!picks.size)
          continue;
        Mask held = state.world ^ bit(s);
        auto& by_slot = seen[held];
        int n = 0;
        for (int i = 0; i < int(places.size()); ++i) {
          available[n] = i;
          n += !(held & places[i].invalidating);
        }
        for (auto [cost, pick] : picks) {
          Best<12> best;
          const auto& costs = carrying(pick);
          for (int j : std::span(available).first(n)) {
            const auto& place = places[j];
            best.add(costs[j] + cost + place.penalty, place.index);
          }

          // Rank poses before collapsing repeated parking slots.
          for (auto [score, place] : best) {
            int target_slot = slot[place];
            int& id = by_slot[target_slot];
            if (!id) {
              next.push_back({});
              id = next.size();
            } else if (score >= next[id - 1].score) {
              continue;
            }
            next[id - 1] = {
                held | bit(target_slot), score, score, parent, pick, place};
          }
        }
      }
    }
    return next;
  }

  void prune(std::vector<State>& next, int depth) const {
    auto cheaper = [&](const State& a, const State& b) {
      if (a.score != b.score)
        return a.score < b.score;
      if (a.world != b.world)
        return a.world < b.world;
      return slot[a.place] < slot[b.place];
    };
    if (!multi) {
      if (next.size() > 3u * width) {
        std::nth_element(next.begin(), next.begin() + 3 * width, next.end(),
                         cheaper);
        next.resize(3 * width);
      }
      int needed = std::popcount(required) - depth - 2;
      size_t kept = 0;
      for (auto state : next) {
        Mask remaining = required & state.world;
        if (remaining & ~pickups.available(state.world))
          continue;
        int capacity = std::popcount(parking.available(state.world));
        if (capacity < needed)
          continue;
        state.priority -= (dense ? 2.4 : 0.8) * capacity;
        next[kept++] = state;
      }
      next.resize(kept);
    }
    auto better = [&](const State& a, const State& b) {
      return a.priority == b.priority ? cheaper(a, b) : a.priority < b.priority;
    };
    size_t n = std::min<size_t>(width, next.size());
    std::partial_sort(next.begin(), next.begin() + n, next.end(), better);
    next.resize(n);
  }
};

using Dependencies = std::vector<std::span<const Mask>>;

Mask blockers(const Dependencies& deps, int goal) {
  // First find a feasible upper bound and exclude circular dependencies.
  std::vector<Mask> plans(goal + 1);
  Mask possible = 0;
  for (int pass = 0; pass <= goal; ++pass) {
    auto old = plans;
    for (int i = 0; i <= goal; ++i) {
      for (Mask option : deps[i]) {
        if (option & ~possible)
          continue;
        Mask plan = bit(i);
        for (; option; option &= option - 1)
          plan |= plans[std::countr_zero(option)];
        if (!plans[i] || std::popcount(plan) < std::popcount(plans[i])) {
          plans[i] = plan;
          possible |= bit(i);
        }
      }
    }
    if (old == plans)
      break;
  }
  Mask upper = plans[goal];
  if (!upper)
    return 0;

  using Entry = std::pair<int, Mask>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
  queue.emplace(1, bit(goal));
  std::unordered_set<Mask> seen{bit(goal)};
  for (int step = 0; step < 200 && !queue.empty(); ++step) {
    auto [count, required] = queue.top();
    queue.pop();
    if (count >= std::popcount(upper))
      break;
    Mask remaining = required;
    while (remaining) {
      Mask last = remaining;
      for (Mask rest = last; rest; rest &= rest - 1) {
        int i = std::countr_zero(rest);
        for (Mask option : deps[i])
          if (!(option & ~(required ^ remaining))) {
            remaining ^= bit(i);
            break;
          }
      }
      if (!(remaining & bit(goal)))
        return required;
      if (last == remaining)
        break;
    }
    // Only a dead end requires adding prerequisites to this set.
    for (; remaining; remaining &= remaining - 1) {
      for (Mask option : deps[std::countr_zero(remaining)]) {
        Mask next = required | option;
        if (!(option & ~possible) && seen.insert(next).second)
          queue.emplace(std::popcount(next), next);
      }
    }
  }
  return upper;
}
}  // namespace

extern "C" int64_t required_slots(int goal,
                                  const int64_t* offsets,
                                  const Mask* masks) try {
  Dependencies deps;
  for (int i = 0; i <= goal; ++i)
    deps.emplace_back(masks + offsets[i], offsets[i + 1] - offsets[i]);
  return blockers(deps, goal);
} catch (const std::bad_alloc&) {
  return -1;
}

extern "C" int beam(int count,
                    const int64_t* slot,
                    const double* q,
                    const Mask* blocks,
                    int goal,
                    Mask required,
                    const double* home,
                    const double* dest,
                    const char* scene,
                    int width,
                    int64_t* sequences,
                    double* scores,
                    int* columns) try {
  Search search{count,    slot, q,    blocks, goal,
                required, home, dest, scene,  width};
  return search.solve(sequences, scores, *columns);
} catch (const std::bad_alloc&) {
  return -1;
}
