/** A friend's name on my own screen: the remark I wrote, else their own name.
 *  Never for text that someone else will read. */
export const nameForMe = friend => friend.remark || friend.display_name
